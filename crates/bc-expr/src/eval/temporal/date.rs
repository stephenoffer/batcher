//! Date/time evaluation for `Expr::Date`/`DateTrunc`/`DateOffset`, the event-time window
//! keys, and dtype parsing (split out of `lib.rs`). The per-row month and day shifts live in
//! `shift`.

use std::sync::Arc;

use arrow::array::{ArrayRef, Date32Array, Int64Array, TimestampMicrosecondArray};
use arrow::compute::cast;
use arrow::datatypes::DataType;

use crate::{DateFunc, ExprError};

/// Evaluate a date/time field extraction (→ Int64, preserving nulls).
pub(crate) fn eval_date(func: DateFunc, arr: &ArrayRef) -> Result<ArrayRef, ExprError> {
    use arrow::compute::kernels::temporal::DatePart;
    use arrow::datatypes::TimeUnit;

    // A text column is parsed as a timestamp first, uniformly.
    //
    // Half of this function already did that as a side effect of how it computed:
    // `dayname`, `last_day`, `is_leap_year` and friends cast to Timestamp(µs) before
    // doing their own work, so they accepted a string column, while `year`, `month` and
    // `second` handed the array straight to Arrow's `date_part` kernel and failed with
    // "Year does not support: Utf8". Which of the twenty-one functions worked on text was
    // therefore an accident of implementation, not a decision — and the ones that failed
    // are the common ones.
    //
    // Hoisting the cast here makes the whole family agree. It also makes a Spark or
    // pandas port work unchanged (`year('2016-07-30')` is legal Spark); DuckDB rejects the
    // string form outright, so this accepts *more* than the oracle rather than answering
    // differently from it, which is the only direction a compatibility convenience may go.
    if matches!(arr.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
        let parsed = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
        return eval_date(func, &parsed);
    }

    // An all-null column types as `Null`, which is a real type and not an error: it is what
    // `SELECT NULL AS x`, an all-`None` column, and a left join that matched nothing all
    // produce. Arithmetic, `cast` and `coalesce` already answer null for it, and the
    // aggregate, string, list and math families were each taught to; the temporal one still
    // handed the array to Arrow's kernel, which reported "Year does not support: Null" and
    // failed the query. Hoisting the cast here covers all twenty-one functions at once, the
    // same way the text coercion above does, and DuckDB returns NULL for every one.
    if matches!(arr.data_type(), DataType::Null) {
        let nulls = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
        return eval_date(func, &nulls);
    }

    // A duration is not an instant: its fields are components, read by their own rule.
    if let DataType::Duration(unit) = arr.data_type() {
        return super::fields::eval_duration_part(func, arr, unit);
    }

    // The instant-valued functions read the stored count at its own resolution, before any
    // zone or microsecond cast can touch it.
    if matches!(func, DateFunc::EpochNs | DateFunc::Nanosecond) {
        return super::fields::eval_precise(func, arr);
    }

    // Every calendar field of a zoned instant is read on its zone's wall clock. `epoch` is
    // the one exception: it counts the instant, which the zone does not change.
    if !matches!(func, DateFunc::Epoch) {
        if let Some(local) = super::timezone::as_wall_clock(arr)? {
            return eval_date(func, &local);
        }
    }

    // `epoch` isn't a date-part: whole seconds since the Unix epoch, as Int64.
    //
    // The division MUST floor, not truncate toward zero. Arrow's
    // Timestamp(µs)→Timestamp(s) cast truncates, which put every sub-second instant
    // *before* 1970 in the wrong second: 1969-12-31T23:59:59.5 (−500_000 µs) came
    // back as second 0 — i.e. 1970-01-01, one second late, and indistinguishable
    // from 1970-01-01T00:00:00.5. Flooring agrees with `date_trunc('second', …)`
    // and with DuckDB (whose `epoch` is a DOUBLE: −0.5 → floor → −1).
    if let DateFunc::Epoch = func {
        use arrow::array::{Array, AsArray};
        use arrow::datatypes::Int64Type;

        let per_sec: i64 = match arr.data_type() {
            DataType::Timestamp(TimeUnit::Second, _) => 1,
            DataType::Timestamp(TimeUnit::Millisecond, _) => 1_000,
            DataType::Timestamp(TimeUnit::Microsecond, _) => 1_000_000,
            DataType::Timestamp(TimeUnit::Nanosecond, _) => 1_000_000_000,
            // Date32/Date64 carry no sub-second part, so seconds are exact — and the
            // second cast cannot overflow i64 the way a µs cast of a far-future date can.
            _ => {
                let secs = cast(arr, &DataType::Timestamp(TimeUnit::Second, None))?;
                return Ok(cast(&secs, &DataType::Int64)?);
            }
        };
        let raw = cast(arr, &DataType::Int64)?;
        let r = raw.as_primitive::<Int64Type>();
        let out: Int64Array = (0..r.len())
            .map(|i| (!r.is_null(i)).then(|| floor_div(r.value(i), per_sec)))
            .collect();
        return Ok(Arc::new(out));
    }

    // `dayname`/`monthname` return strings (chrono %A / %B), not date-parts. Cast to
    // Timestamp(Microsecond) then format each non-null instant; null → null.
    if matches!(func, DateFunc::Dayname | DateFunc::Monthname) {
        use arrow::array::{Array, AsArray, StringBuilder};
        use chrono::DateTime;
        let micros = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
        let ts = micros.as_primitive::<arrow::datatypes::TimestampMicrosecondType>();
        let mut b = StringBuilder::with_capacity(ts.len(), ts.len() * 8);
        for i in 0..ts.len() {
            if ts.is_null(i) {
                b.append_null();
                continue;
            }
            match DateTime::from_timestamp_micros(ts.value(i)) {
                Some(dt) => {
                    let naive = dt.naive_utc();
                    let fmt = match func {
                        DateFunc::Dayname => naive.format("%A"),
                        DateFunc::Monthname => naive.format("%B"),
                        _ => unreachable!("matched dayname/monthname above"),
                    };
                    b.append_value(fmt.to_string());
                }
                None => b.append_null(),
            }
        }
        return Ok(Arc::new(b.finish()));
    }

    // `isodow` (Monday = 1 … Sunday = 7): Arrow's DayOfWeekMonday0 gives Monday = 0
    // … Sunday = 6, so add 1. Widen to Int64; nulls propagate.
    if let DateFunc::Isodow = func {
        use arrow::array::{Array, Int32Array};
        if let Some(fast) = super::civil::extract(func, arr) {
            return Ok(fast);
        }
        let part = arrow::compute::kernels::temporal::date_part(arr, DatePart::DayOfWeekMonday0)?;
        let dow =
            part.as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| ExprError::ExpectedType {
                    func: "isodow".into(),
                    want: "an Int32 day-of-week kernel result",
                    got: crate::error::type_name(part.data_type()),
                })?;
        let out: Int64Array = (0..dow.len())
            .map(|i| (!dow.is_null(i)).then(|| i64::from(dow.value(i)) + 1))
            .collect();
        return Ok(Arc::new(out));
    }

    // `century`/`decade`/`millennium` are derived from the extracted year (DuckDB):
    //   century    = (Y - 1).div_euclid(100) + 1   (e.g. 2021 → 21, 1999/2000 → 20)
    //   decade     = Y.div_euclid(10)              (e.g. 2021 → 202)
    //   millennium = (Y - 1).div_euclid(1000) + 1  (e.g. 2021 → 3, 2000 → 2)
    if matches!(
        func,
        DateFunc::Century | DateFunc::Decade | DateFunc::Millennium
    ) {
        use arrow::array::{Array, Int32Array};
        let years = arrow::compute::kernels::temporal::date_part(arr, DatePart::Year)?;
        let y =
            years
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| ExprError::ExpectedType {
                    func: "century/decade/millennium".into(),
                    want: "an Int32 year kernel result",
                    got: crate::error::type_name(years.data_type()),
                })?;
        let out: Int64Array = (0..y.len())
            .map(|i| {
                (!y.is_null(i)).then(|| {
                    let yr = i64::from(y.value(i));
                    match func {
                        DateFunc::Century => (yr - 1).div_euclid(100) + 1,
                        DateFunc::Decade => yr.div_euclid(10),
                        DateFunc::Millennium => (yr - 1).div_euclid(1000) + 1,
                        _ => unreachable!("matched century/decade/millennium above"),
                    }
                })
            })
            .collect();
        return Ok(Arc::new(out));
    }

    // `last_day` returns the last day of the instant's month at 00:00:00, as a
    // Timestamp(Microsecond) (mirrors how `date_trunc` builds its result). Null →
    // null. Computed via chrono: first day of the next month minus one day.
    if let DateFunc::LastDay = func {
        use arrow::array::{Array, AsArray};
        use arrow::datatypes::{Int64Type, TimeUnit};
        use chrono::{DateTime, Datelike, NaiveDate};

        let ts = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
        let micros = cast(&ts, &DataType::Int64)?;
        let m = micros.as_primitive::<Int64Type>();

        let last_day = |us: i64| -> Option<i64> {
            let d = DateTime::from_timestamp_micros(us)?.naive_utc().date();
            let (y, mo) = (d.year(), d.month());
            // First day of the following month, then step back one day.
            let (ny, nmo) = if mo == 12 { (y + 1, 1) } else { (y, mo + 1) };
            let first_next = NaiveDate::from_ymd_opt(ny, nmo, 1)?;
            let last = first_next.pred_opt()?;
            last.and_hms_opt(0, 0, 0)?
                .and_utc()
                .timestamp_micros()
                .into()
        };

        let out: Int64Array = (0..m.len())
            .map(|i| {
                if m.is_null(i) {
                    None
                } else {
                    last_day(m.value(i))
                }
            })
            .collect();
        let stamps = cast(
            &(Arc::new(out) as ArrayRef),
            &DataType::Timestamp(TimeUnit::Microsecond, None),
        )?;
        // A **date**, not a timestamp — `last_day` names a day, and DuckDB, Spark and
        // Polars all return a DATE for either input type. Returning midnight-of-that-day
        // as a timestamp was visible to a user as `2024-03-31 00:00:00` beside their
        // other date columns, changed the column's type in a `with_columns`, and forced
        // every differential test of it to cast DuckDB's answer to compare at all.
        return Ok(cast(&stamps, &DataType::Date32)?);
    }

    // `is_leap_year` (→ Bool), `days_in_month` (→ Int64), `iso_year` (→ Int64):
    // calendar-derived via chrono.
    if matches!(
        func,
        DateFunc::IsLeapYear | DateFunc::DaysInMonth | DateFunc::IsoYear
    ) {
        use arrow::array::{Array, AsArray, BooleanArray};
        use arrow::datatypes::{Int64Type, TimeUnit};
        use chrono::{DateTime, Datelike, NaiveDate};

        let ts = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
        let micros = cast(&ts, &DataType::Int64)?;
        let m = micros.as_primitive::<Int64Type>();

        if let DateFunc::IsLeapYear = func {
            let out: BooleanArray = (0..m.len())
                .map(|i| {
                    (!m.is_null(i)).then(|| {
                        DateTime::from_timestamp_micros(m.value(i)).is_some_and(|dt| {
                            NaiveDate::from_ymd_opt(dt.naive_utc().year(), 2, 29).is_some()
                        })
                    })
                })
                .collect();
            return Ok(Arc::new(out));
        }

        let out: Int64Array = (0..m.len())
            .map(|i| {
                if m.is_null(i) {
                    return None;
                }
                let d = DateTime::from_timestamp_micros(m.value(i))?
                    .naive_utc()
                    .date();
                match func {
                    DateFunc::DaysInMonth => {
                        let (y, mo) = (d.year(), d.month());
                        let (ny, nmo) = if mo == 12 { (y + 1, 1) } else { (y, mo + 1) };
                        let first_next = NaiveDate::from_ymd_opt(ny, nmo, 1)?;
                        let first_this = NaiveDate::from_ymd_opt(y, mo, 1)?;
                        Some((first_next - first_this).num_days())
                    }
                    DateFunc::IsoYear => Some(i64::from(d.iso_week().year())),
                    _ => unreachable!("matched is_leap_year/days_in_month/iso_year above"),
                }
            })
            .collect();
        return Ok(Arc::new(out));
    }

    // The date parts a query groups by take the integer-arithmetic path when the type allows.
    if let Some(fast) = super::civil::extract(func, arr) {
        return Ok(fast);
    }
    let part = match func {
        DateFunc::Year => DatePart::Year,
        DateFunc::Month => DatePart::Month,
        DateFunc::Day => DatePart::Day,
        DateFunc::Hour => DatePart::Hour,
        DateFunc::Minute => DatePart::Minute,
        DateFunc::Second => DatePart::Second,
        DateFunc::Quarter => DatePart::Quarter,
        DateFunc::Week => DatePart::Week,
        DateFunc::DayOfWeek => DatePart::DayOfWeekSunday0,
        DateFunc::DayOfYear => DatePart::DayOfYear,
        DateFunc::Epoch => unreachable!("handled above"),
        DateFunc::Dayname | DateFunc::Monthname => unreachable!("handled above"),
        DateFunc::Isodow | DateFunc::Century | DateFunc::Decade => {
            unreachable!("handled above")
        }
        DateFunc::Millennium | DateFunc::LastDay => unreachable!("handled above"),
        DateFunc::IsLeapYear | DateFunc::DaysInMonth | DateFunc::IsoYear => {
            unreachable!("handled above")
        }
        DateFunc::EpochNs | DateFunc::Nanosecond => unreachable!("handled above"),
    };
    // `date_part` yields Int32; widen to Int64 for a uniform numeric type.
    let i32s = arrow::compute::kernels::temporal::date_part(arr, part)?;
    Ok(cast(&i32s, &DataType::Int64)?)
}

/// `date_trunc(unit, ts)` — truncate each timestamp to the start of `unit`,
/// returning Timestamp(microsecond). Calendar-correct via chrono.
///
/// The default answers a Timestamp for a Date input too, because DuckDB does
/// (`typeof(date_trunc('month', DATE '2024-02-15'))` is `TIMESTAMP`). Two flags restore
/// Polars' reading without a second spelling:
///
/// * `preserve_type` answers a Date32 for a Date32 input (Polars `dt.truncate`). A
///   Timestamp input is unaffected.
/// * `keep_time` truncates only the calendar part and adds the input's time of day back
///   (Polars `dt.month_start`, where 2024-02-15 13:45 rolls back to 2024-02-01 13:45). It
///   is only meaningful for a unit of a day or coarser, and errors for a finer one rather
///   than returning the input unchanged under a name that promised a truncation.
pub(crate) fn eval_date_trunc(
    arr: &ArrayRef,
    unit: &str,
    preserve_type: bool,
    keep_time: bool,
) -> Result<ArrayRef, ExprError> {
    // A zoned instant truncates on its own zone's calendar and stays in that zone (DuckDB
    // `date_trunc` on a TIMESTAMPTZ, Polars `dt.truncate`).
    if let Some(out) =
        super::timezone::on_wall_clock(arr, |local| truncate_to_timestamp(local, unit, keep_time))?
    {
        return Ok(out);
    }
    // A DATE truncated to a day or coarser is day arithmetic (`civil::truncate_date32`); the
    // general path below takes every other unit, type and range.
    if !keep_time {
        if let Some(days) = super::civil::truncate_date32(arr, unit) {
            if preserve_type {
                return Ok(days);
            }
            let micros = arrow::datatypes::TimeUnit::Microsecond;
            return Ok(cast(&days, &DataType::Timestamp(micros, None))?);
        }
    }
    let out = truncate_to_timestamp(arr, unit, keep_time)?;
    if preserve_type && matches!(arr.data_type(), DataType::Date32) {
        // A Date32 has no time of day, so the truncated instant is always a midnight and
        // the cast is exact.
        return Ok(cast(&out, &DataType::Date32)?);
    }
    Ok(out)
}

/// The DuckDB `date_trunc` body: floor each instant to `unit` as Timestamp(µs), adding the
/// time of day back when `keep_time` is set.
fn truncate_to_timestamp(
    arr: &ArrayRef,
    unit: &str,
    keep_time: bool,
) -> Result<ArrayRef, ExprError> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{Int64Type, TimeUnit};
    use chrono::{DateTime, Datelike, NaiveDate, Timelike};

    const MICROS_PER_DAY: i64 = 86_400_000_000;
    if keep_time
        && matches!(
            unit,
            "hour"
                | "minute"
                | "second"
                | "millisecond"
                | "milliseconds"
                | "microsecond"
                | "microseconds"
        )
    {
        return Err(ExprError::MissingArgument {
            func: "date_trunc".into(),
            arg: "a unit of a day or coarser (keep_time keeps the clock, so a sub-day unit \
                  would truncate nothing)",
        });
    }

    let ts = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
    let micros = cast(&ts, &DataType::Int64)?;
    let m = micros.as_primitive::<Int64Type>();

    let truncate = |us: i64| -> Option<i64> {
        // Sub-second units floor the raw micros directly (correct for pre-1970,
        // where flooring toward −∞ differs from truncating toward zero).
        match unit {
            "microsecond" | "microseconds" => return Some(us),
            "millisecond" | "milliseconds" => return Some(floor_div(us, 1_000) * 1_000),
            _ => {}
        }
        let dt = DateTime::from_timestamp_micros(us)?.naive_utc();
        let d = dt.date();
        let midnight = |nd: NaiveDate| nd.and_hms_opt(0, 0, 0);
        let out = match unit {
            "millennium" | "millenium" => midnight(NaiveDate::from_ymd_opt(
                i64::from(d.year()).div_euclid(1000) as i32 * 1000,
                1,
                1,
            )?)?,
            "century" => midnight(NaiveDate::from_ymd_opt(
                i64::from(d.year()).div_euclid(100) as i32 * 100,
                1,
                1,
            )?)?,
            "decade" => midnight(NaiveDate::from_ymd_opt(
                i64::from(d.year()).div_euclid(10) as i32 * 10,
                1,
                1,
            )?)?,
            "year" => midnight(NaiveDate::from_ymd_opt(d.year(), 1, 1)?)?,
            // First month of the quarter: 1, 4, 7, 10.
            "quarter" => midnight(NaiveDate::from_ymd_opt(
                d.year(),
                (d.month0() / 3) * 3 + 1,
                1,
            )?)?,
            "month" => midnight(NaiveDate::from_ymd_opt(d.year(), d.month(), 1)?)?,
            // ISO week starts Monday; step back to the most recent Monday.
            "week" => {
                let back = i64::from(d.weekday().num_days_from_monday());
                midnight(d.checked_sub_signed(chrono::Duration::try_days(back)?)?)?
            }
            "day" => d.and_hms_opt(0, 0, 0)?,
            "hour" => d.and_hms_opt(dt.hour(), 0, 0)?,
            "minute" => d.and_hms_opt(dt.hour(), dt.minute(), 0)?,
            "second" => d.and_hms_opt(dt.hour(), dt.minute(), dt.second())?,
            _ => return None,
        };
        Some(out.and_utc().timestamp_micros())
    };

    // Reject an unknown unit up front (so a typo errors rather than nulls out).
    if !matches!(
        unit,
        "millennium"
            | "millenium"
            | "century"
            | "decade"
            | "year"
            | "quarter"
            | "month"
            | "week"
            | "day"
            | "hour"
            | "minute"
            | "second"
            | "millisecond"
            | "milliseconds"
            | "microsecond"
            | "microseconds"
    ) {
        return Err(ExprError::MissingArgument {
            func: "date_trunc".into(),
            arg: "unit (millennium|century|decade|year|quarter|month|week|day|\
                  hour|minute|second|millisecond|microsecond)",
        });
    }
    let out: Int64Array = (0..m.len())
        .map(|i| {
            if m.is_null(i) {
                return None;
            }
            let us = m.value(i);
            let floor = truncate(us)?;
            if keep_time {
                // The time of day is the floored remainder, so a pre-1970 instant keeps
                // the clock it reads rather than a negative offset.
                floor.checked_add(us - floor_div(us, MICROS_PER_DAY) * MICROS_PER_DAY)
            } else {
                Some(floor)
            }
        })
        .collect();
    Ok(cast(
        &(Arc::new(out) as ArrayRef),
        &DataType::Timestamp(TimeUnit::Microsecond, None),
    )?)
}

/// `offset_by` — shift a Date32/Timestamp by `months` calendar months (end-of-month
/// clamping), `days` exact days, and `micros` exact microseconds. Type-preserving;
/// `micros != 0` on a Date32 errors. Null → null.
pub(crate) fn eval_date_offset(
    arr: &ArrayRef,
    months: i64,
    days: i64,
    micros: i64,
) -> Result<ArrayRef, ExprError> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{Date32Type, Int64Type, TimeUnit};
    use bc_arrow::TypedOffset;

    // The scalar arithmetic — month-end clamping, exact days, and the checked-overflow-to-null
    // rule — lives in `bc_arrow::offset`, because the window frame and ASOF-tolerance paths in
    // `bc-runtime` ask the identical question and cannot reach this crate. What stays here is
    // the array plumbing and the type-specific errors.
    let offset = TypedOffset::new(months, days, micros);

    // A text column is parsed as a timestamp first, and an all-null one typed as an instant —
    // the same two hoists `eval_date` does, for the same reason. `offset_by` was the one member
    // of the family that had neither, so `col('s').dt.offset_by('1d')` over a string column
    // failed with `unknown cast target type: offset_by on Utf8` while `year`, `truncate` and
    // `strftime` over that same column all answered. That made the family's uniformity — which
    // is what the hoist in `eval_date` exists to establish — false at exactly one node.
    if matches!(
        arr.data_type(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Null
    ) {
        let parsed = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
        return eval_date_offset(&parsed, months, days, micros);
    }

    // On a zoned instant, months and days are *local* calendar units — a day after 12:00 EST
    // on the eve of a DST change is 12:00 EDT, 23 elapsed hours — while the sub-day part is
    // elapsed time. So the calendar part runs on the wall clock and the fixed part on the
    // instant, in that order (Polars `offset_by`).
    if months != 0 || days != 0 {
        if let Some(local) =
            super::timezone::on_wall_clock(arr, |wall| eval_date_offset(wall, months, days, 0))?
        {
            return eval_date_offset(&local, 0, 0, micros);
        }
    }

    match arr.data_type() {
        DataType::Date32 => {
            if micros != 0 {
                return Err(ExprError::MissingArgument {
                    func: "offset_by".into(),
                    arg: "a sub-day offset (h/m/s) on a Date — cast to timestamp first",
                });
            }
            let a = arr.as_primitive::<Date32Type>();
            let out: Date32Array = (0..a.len())
                .map(|i| {
                    if a.is_null(i) {
                        return None;
                    }
                    offset
                        .shift_scalar(&DataType::Date32, i64::from(a.value(i)), 1)
                        .map(|d| d as i32)
                })
                .collect();
            Ok(Arc::new(out))
        }
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            let ty = arr.data_type().clone();
            let m = cast(arr, &DataType::Int64)?;
            let a = m.as_primitive::<Int64Type>();
            let out: TimestampMicrosecondArray = (0..a.len())
                .map(|i| {
                    if a.is_null(i) {
                        return None;
                    }
                    offset.shift_scalar(&ty, a.value(i), 1)
                })
                .collect();
            // The zone label survives: the declared type of a shift is its input's type.
            Ok(Arc::new(out.with_timezone_opt(timestamp_zone(arr))))
        }
        other => Err(ExprError::UnknownType(format!("offset_by on {other}"))),
    }
}

/// Map a type name (the wire contract) to an Arrow `DataType`.
///
/// Thin wrapper over the canonical [`bc_arrow::dtype_from_name`] table — the
/// single home for the name↔type vocabulary across every tier — surfacing the
/// `bc-expr` error on an unknown name.
pub(crate) fn parse_dtype(name: &str) -> Result<DataType, ExprError> {
    bc_arrow::dtype_from_name(name).ok_or_else(|| ExprError::UnknownType(name.to_string()))
}

/// Floor-divide `a` by positive `b` (rounds toward −∞, unlike Rust's `/`).
fn floor_div(a: i64, b: i64) -> i64 {
    let q = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    }
}

/// The input's timezone, when it has one. `window_start`/`window_buckets` label an
/// instant with the window containing it, so the label must carry the same timezone the
/// instant did: dropping it turns a `Timestamp(us, "UTC")` column into a naive one with
/// the right value and a type that no longer says what the value means, which anything
/// rendering a local time downstream reads as a wrong answer. The *unit* is deliberately
/// normalized to microseconds instead of preserved, matching `date_trunc` and the rest of
/// the temporal surface — the boundaries are microsecond quantities either way.
fn timestamp_zone(arr: &ArrayRef) -> Option<Arc<str>> {
    match arr.data_type() {
        DataType::Timestamp(_, tz) => tz.clone(),
        _ => None,
    }
}

/// `window_start(ts, width, origin)` — the start of the fixed-width tumbling window
/// containing each instant: `origin + ⌊(t−origin)/width⌋·width`. → Timestamp(us), keeping
/// the input's timezone.
pub(crate) fn eval_window_start(
    arr: &ArrayRef,
    width_micros: i64,
    origin_micros: i64,
) -> Result<ArrayRef, ExprError> {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::{Int64Type, TimeUnit};

    if width_micros <= 0 {
        return Err(ExprError::MissingArgument {
            func: "window_start".into(),
            arg: "width (must be > 0)",
        });
    }
    let zone = timestamp_zone(arr);
    let ts = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
    let micros = cast(&ts, &DataType::Int64)?;
    let m = micros.as_primitive::<Int64Type>();
    let out: Int64Array = (0..m.len())
        .map(|i| {
            (!m.is_null(i)).then(|| {
                origin_micros + floor_div(m.value(i) - origin_micros, width_micros) * width_micros
            })
        })
        .collect();
    Ok(cast(
        &(Arc::new(out) as ArrayRef),
        &DataType::Timestamp(TimeUnit::Microsecond, zone),
    )?)
}

/// `window_buckets(ts, width, slide)` — the starts of every sliding window that
/// contains each instant, as a `List<Timestamp(us)>`. A window with start `s = k·slide`
/// contains `t` iff `s ≤ t < s+width`, so `k ∈ (⌊(t−width)/slide⌋, ⌊t/slide⌋]`.
pub(crate) fn eval_window_buckets(
    arr: &ArrayRef,
    width_micros: i64,
    slide_micros: i64,
) -> Result<ArrayRef, ExprError> {
    use arrow::array::{Array, AsArray, Int64Builder, ListArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{Field, Int64Type, TimeUnit};

    if width_micros <= 0 || slide_micros <= 0 {
        return Err(ExprError::MissingArgument {
            func: "window_buckets".into(),
            arg: "width/slide (must be > 0)",
        });
    }
    let zone = timestamp_zone(arr);
    let ts = cast(arr, &DataType::Timestamp(TimeUnit::Microsecond, None))?;
    let micros = cast(&ts, &DataType::Int64)?;
    let m = micros.as_primitive::<Int64Type>();
    let mut values = Int64Builder::new();
    let mut lengths: Vec<usize> = Vec::with_capacity(m.len());
    for i in 0..m.len() {
        if m.is_null(i) {
            lengths.push(0);
            continue;
        }
        let t = m.value(i);
        let k_hi = floor_div(t, slide_micros);
        let k_lo = floor_div(t - width_micros, slide_micros) + 1;
        let mut n = 0usize;
        let mut k = k_lo;
        while k <= k_hi {
            values.append_value(k * slide_micros);
            n += 1;
            k += 1;
        }
        lengths.push(n);
    }
    let bucket_type = DataType::Timestamp(TimeUnit::Microsecond, zone);
    let child = cast(&(Arc::new(values.finish()) as ArrayRef), &bucket_type)?;
    let field = Arc::new(Field::new("item", bucket_type, true));
    let offsets = OffsetBuffer::from_lengths(lengths);
    Ok(Arc::new(ListArray::new(field, offsets, child, None)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, AsArray, Date32Array};
    use arrow::datatypes::Date32Type;
    use chrono::NaiveDate;

    fn date(y: i32, m: u32, d: u32) -> i32 {
        let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
        (NaiveDate::from_ymd_opt(y, m, d).unwrap() - epoch).num_days() as i32
    }

    #[test]
    fn date32_truncation_by_day_arithmetic_matches_the_chrono_path() {
        // Every day from 1890 to 2110 (across the lookup table's edges), the extremes chrono
        // represents, nulls, and garbage under a null slot.
        let mut days: Vec<Option<i32>> = (date(1890, 1, 1)..date(2110, 12, 31)).map(Some).collect();
        days.extend([-96_465_285, -96_465_200, 95_026_236, 95_026_000, -1, 0, 1].map(Some));
        days.push(None);
        let mut arr = Date32Array::from(days);
        let garbage = Date32Array::from(vec![i32::MIN]);
        arr = Date32Array::new(
            [arr.values().as_ref(), garbage.values().as_ref()]
                .concat()
                .into(),
            Some(arrow::buffer::NullBuffer::from(
                (0..=arr.len())
                    .map(|i| i < arr.len() && arr.is_valid(i))
                    .collect::<Vec<_>>(),
            )),
        );
        let arr: ArrayRef = Arc::new(arr);
        for unit in ["day", "week", "month", "quarter", "year"] {
            assert!(
                super::super::civil::truncate_date32(&arr, unit).is_some(),
                "{unit}"
            );
            let chrono_path = truncate_to_timestamp(&arr, unit, false).unwrap();
            for preserve in [false, true] {
                let fast = eval_date_trunc(&arr, unit, preserve, false).unwrap();
                let want = if preserve {
                    cast(&chrono_path, &DataType::Date32).unwrap()
                } else {
                    chrono_path.clone()
                };
                assert_eq!(
                    fast.data_type(),
                    want.data_type(),
                    "{unit} preserve={preserve}"
                );
                assert_eq!(fast.nulls(), want.nulls(), "{unit} preserve={preserve}");
                for i in 0..fast.len() {
                    if fast.is_valid(i) {
                        assert_eq!(
                            arrow::array::make_comparator(&fast, &want, Default::default())
                                .unwrap()(i, i),
                            std::cmp::Ordering::Equal,
                            "{unit} preserve={preserve} row {i}: {:?}",
                            days_at(&arr, i)
                        );
                    }
                }
            }
        }
        // A unit the fast path does not take, and a day too early for a week's margin, are
        // left to the general path.
        assert!(super::super::civil::truncate_date32(&arr, "decade").is_none());
        let early: ArrayRef = Arc::new(Date32Array::from(vec![-96_465_290]));
        assert!(super::super::civil::truncate_date32(&early, "week").is_none());
    }

    fn days_at(arr: &ArrayRef, i: usize) -> i32 {
        arr.as_primitive::<Date32Type>().value(i)
    }

    #[test]
    fn offset_months_clamps_end_of_month() {
        // 2024-01-31 + 1 month → 2024-02-29 (clamp); + days is exact.
        let arr: ArrayRef = Arc::new(Date32Array::from(vec![Some(date(2024, 1, 31)), None]));
        let out = eval_date_offset(&arr, 1, 0, 0).unwrap();
        let o = out.as_primitive::<Date32Type>();
        assert_eq!(o.value(0), date(2024, 2, 29));
        assert!(o.is_null(1));
    }

    #[test]
    fn offset_negative_days() {
        let arr: ArrayRef = Arc::new(Date32Array::from(vec![date(2024, 3, 1)]));
        let out = eval_date_offset(&arr, 0, -1, 0).unwrap();
        assert_eq!(out.as_primitive::<Date32Type>().value(0), date(2024, 2, 29));
    }

    #[test]
    fn epoch_floors_for_pre_1970_subsecond() {
        // Regression: a µs→s cast truncates toward zero, so a sub-second instant just
        // before 1970 wrongly landed in second 0. epoch must FLOOR (match date_trunc
        // and DuckDB's DOUBLE epoch): −500_000 µs → second −1, not 0.
        let arr: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            Some(-500_000), // 1969-12-31T23:59:59.5 → −1
            Some(-1),       // 1969-12-31T23:59:59.999999 → −1
            Some(-1_000_000),
            Some(500_000), //  1970-01-01T00:00:00.5 → 0
            Some(0),
            None,
        ]));
        let out = eval_date(DateFunc::Epoch, &arr).unwrap();
        let e = out.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(e.value(0), -1);
        assert_eq!(e.value(1), -1);
        assert_eq!(e.value(2), -1);
        assert_eq!(e.value(3), 0);
        assert_eq!(e.value(4), 0);
        assert!(e.is_null(5));
    }

    #[test]
    fn offset_huge_interval_nulls_instead_of_panicking() {
        use arrow::datatypes::TimestampMicrosecondType;
        // Regression: `Duration::days(days)` and `NaiveDate + Duration` panic on
        // overflow. A huge offset (or a far-out base date) must yield null, not crash.
        let arr: ArrayRef = Arc::new(Date32Array::from(vec![date(2024, 1, 15)]));
        let out = eval_date_offset(&arr, 0, i64::MAX, 0).unwrap();
        assert!(out.as_primitive::<Date32Type>().is_null(0));

        let ts: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![Some(0i64)]));
        let out = eval_date_offset(&ts, 0, i64::MAX, 0).unwrap();
        assert!(out.as_primitive::<TimestampMicrosecondType>().is_null(0));

        // A far-future Date32 value the epoch offset can't represent → null, no panic.
        let far: ArrayRef = Arc::new(Date32Array::from(vec![i32::MAX]));
        let out = eval_date_offset(&far, 0, 1, 0).unwrap();
        assert!(out.as_primitive::<Date32Type>().is_null(0));
    }

    #[test]
    fn add_months_far_date_nulls_instead_of_panicking() {
        use arrow::array::Int64Array as I64;
        let far: ArrayRef = Arc::new(Date32Array::from(vec![i32::MAX]));
        let months: ArrayRef = Arc::new(I64::from(vec![1i64]));
        let out = crate::eval::temporal::shift::add_months(&far, &months).unwrap();
        assert!(out.as_primitive::<Date32Type>().is_null(0));
    }

    #[test]
    fn offset_subday_on_date_errors() {
        let arr: ArrayRef = Arc::new(Date32Array::from(vec![date(2024, 1, 1)]));
        assert!(eval_date_offset(&arr, 0, 0, 3_600_000_000).is_err());
    }

    #[test]
    fn date_trunc_supports_all_duckdb_units() {
        use arrow::array::AsArray;
        use arrow::datatypes::{TimeUnit, TimestampMicrosecondType};
        use chrono::NaiveDate;

        let ts = |y, mo, d, h, mi, s, us: u32| -> i64 {
            NaiveDate::from_ymd_opt(y, mo, d)
                .unwrap()
                .and_hms_micro_opt(h, mi, s, us)
                .unwrap()
                .and_utc()
                .timestamp_micros()
        };
        let midnight = |y, mo, d| ts(y, mo, d, 0, 0, 0, 0);

        // Two instants: a post-1970 sub-second time and a pre-1970 one (flooring
        // toward −∞ is what makes the sub-second units correct before the epoch).
        let vals = vec![
            Some(ts(2024, 2, 15, 13, 45, 30, 123_456)),
            Some(ts(1969, 6, 15, 13, 45, 30, 500_000)),
            None,
        ];
        let arr: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vals));

        // (unit, expected[0], expected[1]) — expectations match DuckDB date_trunc.
        let cases: &[(&str, i64, i64)] = &[
            ("quarter", midnight(2024, 1, 1), midnight(1969, 4, 1)),
            ("week", midnight(2024, 2, 12), midnight(1969, 6, 9)), // Mondays
            ("decade", midnight(2020, 1, 1), midnight(1960, 1, 1)),
            ("century", midnight(2000, 1, 1), midnight(1900, 1, 1)),
            ("millennium", midnight(2000, 1, 1), midnight(1000, 1, 1)),
            (
                "millisecond",
                ts(2024, 2, 15, 13, 45, 30, 123_000),
                ts(1969, 6, 15, 13, 45, 30, 500_000),
            ),
            (
                "microsecond",
                ts(2024, 2, 15, 13, 45, 30, 123_456),
                ts(1969, 6, 15, 13, 45, 30, 500_000),
            ),
        ];
        for (unit, e0, e1) in cases {
            let out = eval_date_trunc(&arr, unit, false, false).unwrap();
            assert_eq!(
                out.data_type(),
                &DataType::Timestamp(TimeUnit::Microsecond, None)
            );
            let t = out.as_primitive::<TimestampMicrosecondType>();
            assert_eq!(t.value(0), *e0, "unit={unit} row0");
            assert_eq!(t.value(1), *e1, "unit={unit} row1");
            assert!(t.is_null(2), "unit={unit} null row");
        }

        // An unknown unit still errors cleanly (no silent null-out).
        assert!(eval_date_trunc(&arr, "fortnight", false, false).is_err());
    }

    #[test]
    fn date_trunc_answers_a_timestamp_for_a_date_unless_preserve_type() {
        use arrow::datatypes::TimeUnit;
        let arr: ArrayRef = Arc::new(Date32Array::from(vec![
            Some(date(2024, 2, 29)), // leap day
            Some(date(1969, 6, 15)), // pre-epoch
            None,
        ]));
        // DuckDB: `date_trunc('month', DATE ...)` is a TIMESTAMP.
        let plain = eval_date_trunc(&arr, "month", false, false).unwrap();
        assert_eq!(
            plain.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );
        // Polars: a Date stays a Date.
        let kept = eval_date_trunc(&arr, "month", true, false).unwrap();
        let d = kept.as_primitive::<Date32Type>();
        assert_eq!(d.value(0), date(2024, 2, 1));
        assert_eq!(d.value(1), date(1969, 6, 1));
        assert!(d.is_null(2));
        // A timestamp input is untouched by the flag.
        let ts: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![Some(0i64)]));
        let out = eval_date_trunc(&ts, "month", true, false).unwrap();
        assert_eq!(
            out.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );
    }

    #[test]
    fn date_trunc_flags_deserialize_from_the_python_wire_shape() {
        // `tests/unit/data/ir_snapshot_golden.json::date_trunc` and `::date_trunc_flags`.
        let plain: crate::Expr = serde_json::from_str(
            r#"{"e": "date_trunc", "input": {"e": "col", "name": "d"}, "unit": "month"}"#,
        )
        .unwrap();
        assert!(matches!(
            plain,
            crate::Expr::DateTrunc {
                preserve_type: false,
                keep_time: false,
                ..
            }
        ));
        let flagged: crate::Expr = serde_json::from_str(
            r#"{"e": "date_trunc", "input": {"e": "col", "name": "d"}, "keep_time": true,
                "preserve_type": true, "unit": "month"}"#,
        )
        .unwrap();
        assert!(matches!(
            flagged,
            crate::Expr::DateTrunc {
                preserve_type: true,
                keep_time: true,
                ..
            }
        ));
    }

    #[test]
    fn date_trunc_keep_time_rolls_the_date_back_and_keeps_the_clock() {
        use arrow::datatypes::TimestampMicrosecondType;
        let at = |y, mo, d, h, mi, us: u32| -> i64 {
            NaiveDate::from_ymd_opt(y, mo, d)
                .unwrap()
                .and_hms_micro_opt(h, mi, 0, us)
                .unwrap()
                .and_utc()
                .timestamp_micros()
        };
        let arr: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            Some(at(2024, 2, 15, 13, 45, 123_456)),
            Some(at(1969, 12, 31, 23, 59, 500_000)),
            None,
        ]));
        let out = eval_date_trunc(&arr, "month", false, true).unwrap();
        let t = out.as_primitive::<TimestampMicrosecondType>();
        assert_eq!(t.value(0), at(2024, 2, 1, 13, 45, 123_456));
        assert_eq!(t.value(1), at(1969, 12, 1, 23, 59, 500_000));
        assert!(t.is_null(2));
        // A sub-day unit would truncate nothing, so it is refused.
        assert!(eval_date_trunc(&arr, "hour", false, true).is_err());
    }

    #[test]
    fn window_start_keeps_the_inputs_timezone() {
        // A window label is a statement about the same instant the input was, so it must
        // carry the same timezone. Dropping it left the value right and the type lying.
        use arrow::array::TimestampMicrosecondArray;
        use arrow::datatypes::TimeUnit;
        let arr: ArrayRef =
            Arc::new(TimestampMicrosecondArray::from(vec![1_000i64, 250]).with_timezone("UTC"));
        let out = eval_window_start(&arr, 100, 0).unwrap();
        assert_eq!(
            out.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
        );
    }

    #[test]
    fn window_start_leaves_a_naive_column_naive() {
        use arrow::array::TimestampMicrosecondArray;
        use arrow::datatypes::TimeUnit;
        let arr: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![1_000i64]));
        let out = eval_window_start(&arr, 100, 0).unwrap();
        assert_eq!(
            out.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );
    }

    #[test]
    fn window_buckets_keep_the_inputs_timezone_on_the_list_item() {
        use arrow::array::TimestampMicrosecondArray;
        use arrow::datatypes::{Field, TimeUnit};
        let arr: ArrayRef =
            Arc::new(TimestampMicrosecondArray::from(vec![1_000i64]).with_timezone("UTC"));
        let out = eval_window_buckets(&arr, 200, 100).unwrap();
        let item = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        assert_eq!(
            out.data_type(),
            &DataType::List(Arc::new(Field::new("item", item, true)))
        );
    }

    #[test]
    fn window_start_floors_to_width_and_handles_negative() {
        use arrow::datatypes::{TimeUnit, TimestampMicrosecondType};
        // width = 100us; 250→200, 100→100, 99→0, -1→-100 (floored), null→null.
        let arr: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            Some(250),
            Some(100),
            Some(99),
            Some(-1),
            None,
        ]));
        let out = eval_window_start(&arr, 100, 0).unwrap();
        let ts = out.as_primitive::<TimestampMicrosecondType>();
        assert_eq!(
            out.data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, None)
        );
        assert_eq!(ts.value(0), 200);
        assert_eq!(ts.value(1), 100);
        assert_eq!(ts.value(2), 0);
        assert_eq!(ts.value(3), -100);
        assert!(ts.is_null(4));
    }

    #[test]
    fn window_buckets_emits_overlapping_windows() {
        use arrow::array::AsArray;
        use arrow::datatypes::TimestampMicrosecondType;
        // width=100, slide=50 → 2 windows per row. t=120 ∈ windows [50,150) and
        // [100,200): starts {50, 100}. t=0 ∈ only [0,100) (start 0; window [-50,50)
        // also contains 0 → start -50). So t=0 → {-50, 0}.
        let arr: ArrayRef = Arc::new(TimestampMicrosecondArray::from(vec![
            Some(120),
            Some(0),
            None,
        ]));
        let out = eval_window_buckets(&arr, 100, 50).unwrap();
        let list = out.as_list::<i32>();
        let row0 = list.value(0);
        let v0 = row0.as_primitive::<TimestampMicrosecondType>();
        assert_eq!(
            (0..v0.len()).map(|i| v0.value(i)).collect::<Vec<_>>(),
            vec![50, 100]
        );
        let row1 = list.value(1);
        let v1 = row1.as_primitive::<TimestampMicrosecondType>();
        assert_eq!(
            (0..v1.len()).map(|i| v1.value(i)).collect::<Vec<_>>(),
            vec![-50, 0]
        );
        assert_eq!(list.value(2).len(), 0); // null input → empty list
    }
}
