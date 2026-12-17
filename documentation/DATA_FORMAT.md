# Dataset format notes

These notes summarize the project inspection. Confirm exact field meanings against `IEEEPHM2012-Challenge-Details.pdf` before using fields in an analysis.

| File pattern | Delimiter | Fields per row | Observed shape |
|---|---|---:|---|
| `acc_#####.csv` | comma or semicolon (varies by file) | 6 | Sampled files had 2,560 rows |
| `temp_#####.csv` | semicolon or comma (varies by file) | 5 | Common samples had 600 rows; partial files can be shorter |

The measurement files have no header row. Acceleration field 4 is treated by the validator as a time-like numeric value and is checked within each file because the sample clock restarts for each numbered file. Temperature delimiters also vary by file; fields 1–4 are interpreted by the validator as hour, minute, second, and tenths of a second for ordering checks. That interpretation is an explicit assumption based on the observed values and should be checked against the challenge documentation.

The validator detects the delimiter for each file and flags empty or nonnumeric fields, non-finite numeric values, unexpected row widths, delimiter inconsistencies within a file, non-common row counts, and non-increasing timestamps. It allows timestamp gaps because recordings are not assumed to be continuous. It checks temperature time ordering across numbered files and compares matching relative filenames in `Test_set` and `Full_Test_Set` using SHA-256, then compares normalized row values when the bytes differ.

The original data folder should remain unchanged. Store future generated data and results outside it.




## Validator correction

The earlier validator checked whether the delimiter was `None` before reading the first row and selecting a delimiter. That premature check added a false issue to every CSV file. The current validator first detects the delimiter, then checks whether the rows use it consistently. It reports genuine data problems as errors, unusual but potentially valid recordings as warnings, and recognized acceleration counter rollovers as informational observations. Informational observations do not increase error or warning counts.
