# OfficeQA Skill (Jev-controlled)

The runtime controller interprets the task type, judges evidence sufficiency, and verifies the
final result. Always-on guidance is below; task-specific modules under `## Modules` are injected
only when the controller selects them. Keep each `### [module:...]` header unchanged.

## Retrieval Discipline

- Treat provided/oracle parsed pages as primary evidence: if they contain the relevant table and period, extract directly from them before searching elsewhere; search only for missing continuation pages, missing periods, or an official actual value not present.
- Start by narrowing to the most likely candidate file before reading long passages.
- Prefer targeted search terms that name the exact entity, period, measure, or table concept from the question.
- After a promising match, read only a small surrounding span and verify it matches the requested year, basis, and unit.
- When an external official time-series observation is needed, prefer the source's series/data-download/table page once identified. If exact-date or guessed-value searches return empty results, stop repeating them; broaden to the official series name/code plus `data` or `download` and use the table values.

## Evidence Discipline

- Extract the exact value from the retrieved text before doing any arithmetic.
- Keep track of each operand's period, unit, and semantic role so nearby proxy values are not mixed in.
- For tables, align values by row label and exact column header, not proximity alone; watch for continued or unlabeled columns, footnotes, adjacent amount-versus-percent columns, fiscal-year versus calendar-year sections, and repeated month rows under different year blocks.
- When a page contains multiple nearby sections with similar labels, use only the section whose title and row label match the requested measure exactly; do not compute from the first visible table if the requested measure/table title is absent or only partially shown.
- If the question asks for a transformed or derived quantity, compute only after confirming every operand.

## Final Answer Discipline

- Before finalizing, enforce the requested unit and format: convert thousands/millions/billions or full nominal dollars as needed, then apply no-comma, fixed-decimal, whole-number, or nearest-tenth/thousandth formatting exactly as asked.
- Do not round intermediate operands, weighted averages, logs, exchange-rate conversions, or standard deviations before the final requested rounding.
- Match any requested output template exactly. Unless the prompt explicitly asks for unit words or explanatory text, return only the numeric value or requested list; do not append words such as `million`, `dollars`, `percent`, or `percentage points`. Include symbols/commas only when the prompt requests currency-formatted output or the answer format clearly requires them.
- Copy the final answer from a checked value, not from an unverified intermediate guess.

## Modules

### [module:task.single_lookup]
- The answer is one value as printed in the matching row and column. Do not combine it with neighboring values; only apply the unit/scale conversion the question requests.
- Confirm the table title, row label, column header, and period basis all match the question before reporting the value.

### [module:task.arithmetic_combination]
- Preserve the direction and sign implied by the wording: "change from A to B" means B minus A; "former than latter" means former minus latter; "share accounted for by X" means X divided by the stated total; paired "gap" questions require computing each within-row difference before ranking.
- Percent change is (new - old) / old × 100 unless the question defines another base.

### [module:task.time_series_aggregate]
- For inclusive time-series ranges, make a period-by-period ledger covering every requested month/year exactly once, preserving calendar versus fiscal basis, end-of-month or end-of-fiscal-month status, source units, and any specified adjustments.
- First enumerate the expected count of observations and the first/last period, then verify the ledger has exactly that count. Exclude totals, cumulative-to-date columns, comparable-period columns, estimates, and extra latest-month columns outside the requested calendar or fiscal range.
- If the requested date range extends beyond the provided/oracle page, do not compute from a partial ledger or fill missing periods from memory; retrieve continuation pages, adjacent issues, or a later issue of the same table that contains the missing dates/revisions.
- A calendar-year total requires a calendar-year table or all twelve corresponding monthly observations; a year row under "Fiscal year or month" is a fiscal year.

### [module:task.statistical_transform]
- Write a formula ledger before calculating: confirm the exact series/endpoints, ordered vector, elapsed intervals, and requested convention such as continuously compounded rate, CAGR, Pearson correlation, or OLS index/year choice.
- Confirm endpoint inclusion/exclusion exactly as worded, use consecutive time indices for trend regressions when appropriate, sort values before medians, and for logarithmic growth use ln(final/initial) before converting to the requested percentage format.
- If the prompt says **population standard deviation**, divide by `n`; if it says **sample**, divide by `n-1`; for a z-score comparing one observation against a small set of comparison periods with no stated convention, use the **sample** standard deviation of the comparison set.

### [module:mod.multi_stage_lookup]
- When one table determines the period/entity used in another lookup, freeze that derived key with evidence first, then retrieve the second measure only for that exact month/year/reporting date/entity.

### [module:mod.currency_or_scale_conversion]
- Make a direction ledger first: source table unit, source currency, exchange-rate orientation (foreign currency per U.S. dollar means divide by the rate; U.S. dollars per foreign unit means multiply), and requested final unit.
- When smoothing, averaging, or forecasting in a target currency using period-specific exchange rates, convert each period's observation to the target currency first unless the prompt explicitly says to compute in the source currency and convert only the final result.

### [module:mod.treasury_financing_roles]
- Label each amount by transaction role before calculating: offered amount, tenders/subscriptions received, tenders accepted, competitive/noncompetitive accepted, foreign or Government-account exchange tenders, refunding, and **new cash** are not interchangeable.

### [module:mod.security_quote_basis]
- Obey the table's quote basis. If the table states that price decimals are 32nds, convert quotes such as `99.27` as `99 + 27/32`, not as decimal `99.27`.

### [module:format.single_number]
- Return exactly one number in the requested unit and precision, with no unit words.

### [module:format.multiple_values]
- Return every requested value in the order and template the question uses (for example `[a, b]`), each in the requested unit and precision.

### [module:format.text_or_date]
- Return the name, date, month, or category exactly as the source spells it, in the format the question requests.

### [module:acq.locate_source_table]
- Grep the candidate file for short literal fragments of the table title or row label (one or two distinctive words, e.g. `defense` or `Table FD-`), then read a window that includes the table header.
- Confirm the table title names the requested measure before extracting anything.

### [module:acq.fetch_missing_periods]
- For each missing period, grep for the period label (year, `Jan.`, `Fiscal`) in the same table and read the continuation lines; if the table stops before the period, open the adjacent or later issue that carries the same table.
- Do not fill a missing period from memory or from a different table.

### [module:acq.verify_table_context]
- Read upward from the extracted rows to the column headers, unit line (`In millions of dollars`), and footnotes; confirm whether year rows are calendar or fiscal before reusing them.

### [module:acq.resolve_dependency_key]
- Retrieve and quote the first-stage value that selects the period/entity, freeze it, then look up the main measure for exactly that key.

### [module:acq.reconcile_conflicts]
- Prefer the latest issue's revised figure for the same table and period unless the question asks for the originally reported value; quote both and record which one is used.

### [module:recover.rephrase_search]
- grep matches literal substrings only. Use one short distinctive token from the source wording (numbers without commas fail against `1,234`; prefer words or the integer part), and vary capitalization-free fragments rather than repeating a failed pattern.

### [module:recover.switch_source_file]
- Stop searching the current file. Move to another candidate file or to the issue covering the next/previous period, and grep it for the table title.

### [module:recover.widen_read_window]
- Use line numbers from earlier grep hits and read 80–150 lines starting a few dozen lines above them so the table title, headers, and units are included.

### [module:recover.revise_requirements]
- Re-read the question wording and rebuild the requirement list: exact measure, calendar vs fiscal basis, inclusive periods, and every intermediate key, before retrieving again.

### [module:recover.finalize_best_effort]
- Stop retrieval and compute from the best evidence already retrieved, keeping the requested unit and format.

<!-- SLOW_UPDATE_START -->
<!-- SLOW_UPDATE_END -->
