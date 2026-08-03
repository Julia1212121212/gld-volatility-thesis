# Data

The empirical pipeline downloads public data at runtime.

## Sources

- **GLD OHLC prices:** Yahoo Finance
- **U.S. Dollar Index:** Yahoo Finance
- **VIX:** FRED series `VIXCLS`
- **10-year TIPS real yield:** FRED series `DFII10`
- **3-month Treasury yield:** FRED series `DGS3MO`

The repository does not redistribute raw market data. This avoids committing
large generated files and reduces the risk of distributing revised or stale
provider data.

Optional geopolitical-risk data can be supplied locally or through a URL by
using the command-line arguments documented in the main README.
