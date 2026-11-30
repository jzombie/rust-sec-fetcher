use crate::enums::{CacheNamespacePrefix, Url};
use crate::models::InvestmentCompany;
use crate::network::SecClient;
use crate::parsers::parse_investment_companies_csv;
use crate::utils::eastern_time_zone;
use jiff::Timestamp;
use simd_r_drive::utils::NamespaceHasher;
use simd_r_drive_extensions::StorageCacheExt;
use std::error::Error;
use std::sync::{Arc, LazyLock};

static NAMESPACE_HASHER_LATEST_FUNDS_YEAR: LazyLock<Arc<NamespaceHasher>> = LazyLock::new(|| {
    Arc::new(NamespaceHasher::new(
        CacheNamespacePrefix::LatestFundsYear.value(),
    ))
});

/// Attempts to fetch the latest Investment Company Series and Class dataset,
/// falling back to previous years if the request fails.
///
/// # What this returns
///
/// The SEC publishes an annual CSV of every registered investment company
/// series and *class* (share class) on record.  This is the authoritative
/// source for mutual-fund and ETF tickers that are **not** in the operating-
/// company tickers file (`company_tickers.json`):
///
/// - Mutual fund share classes (e.g. `VFINX`, `FXAIX`)
/// - ETF share classes registered under the Investment Company Act
///   (as opposed to grantor trusts like `GLD`)
/// - Closed-end fund tickers
/// - Money-market fund classes
///
/// Each [`InvestmentCompany`] entry carries the registrant CIK, series ID,
/// class ID, class-level ticker symbol, and entity name.  The file is large
/// (~several MB) and is cached locally to avoid repeated downloads.
///
/// # Year-fallback logic
///
/// This function starts from the **current year** and attempts to fetch data.
/// If the request fails (e.g., 404 error because the new year's file is not
/// yet available), it retries with the previous year, continuing until
/// successful or reaching a reasonable fallback limit.
pub async fn fetch_investment_company_series_and_class_dataset(
    sec_client: &SecClient,
) -> Result<Vec<InvestmentCompany>, Box<dyn Error>> {
    let preprocessor_cache = sec_client.get_preprocessor_cache();
    let namespace_hasher = &*NAMESPACE_HASHER_LATEST_FUNDS_YEAR;
    let namespaced_query = namespace_hasher.namespace(b"latest_funds_year");

    let (mut year, is_cached_year) =
        match preprocessor_cache.read_with_ttl::<usize>(&namespaced_query) {
            Ok(Some(year)) => (year, true),
            _ => (
                Timestamp::now()
                    .to_zoned_datetime(eastern_time_zone())
                    .year() as usize,
                false,
            ),
        };

    let mut result = None;

    while year >= 2024 {
        match fetch_investment_company_series_and_class_dataset_for_year(year, sec_client).await {
            Ok(data) => {
                result = Some(data);
                break;
            }
            Err(_) => year -= 1,
        }
    }

    if !is_cached_year {
        // TODO: Don't hardcode `1 week` here
        preprocessor_cache
            .write_with_ttl::<usize>(&namespaced_query, &year, 60 * 60 * 24 * 7)
            .ok();
    }

    if result.is_none() {
        return Err("Failed to fetch dataset from any available year.".into());
    }

    Ok(result.unwrap())
}

/// Fetches the Investment Company Series and Class dataset for a specific year.
///
/// # Arguments
/// - `sec_client` - A reference to an instance of `SecClient` used for HTTP requests.
/// - `year` - The target **year** to fetch (e.g., 2024).
///
/// # Returns
/// Returns `Result<Vec<InvestmentCompany>, Box<dyn Error>>`, where:
/// - `Ok(Vec<InvestmentCompany>)` contains the parsed investment companies.
/// - `Err(Box<dyn Error>)` if the request fails.
pub async fn fetch_investment_company_series_and_class_dataset_for_year(
    year: usize,
    sec_client: &SecClient,
) -> Result<Vec<InvestmentCompany>, Box<dyn Error>> {
    let url = Url::InvestmentCompanySeriesAndClassDataset(year).value();

    let throttle_policy_override = {
        let mut policy = sec_client.get_throttle_policy();

        policy.max_retries = 2;

        policy
    };

    let response = sec_client
        .raw_request(
            reqwest::Method::GET,
            &url,
            None,
            Some(throttle_policy_override),
        )
        .await?;
    let byte_array = response.bytes().await?;

    parse_investment_companies_csv(byte_array)
}

// TODO: Remove?
// pub async fn fetch_investment_company_series_and_class_dataset(
//     sec_client: &SecClient,
//     year: usize,
// ) -> Result<Vec<u8>, Box<dyn Error>> {
//     let url = format!(
//         "https://www.sec.gov/files/investment/data/other/investment-company-series-and-class-information/investment-company-series-class-{}.csv",
//         year
//     );

//     let response = sec_client
//         .raw_request(reqwest::Method::GET, &url, None)
//         .await?;
//     let byte_array = response.bytes().await?;

//     // TODO: Move to `parsers`

//     let cursor = Cursor::new(&byte_array);
//     let mut reader = ReaderBuilder::new().from_reader(cursor);

//     // Extract headers first
//     let headers = reader.headers()?.clone();

//     // let ticker_index = headers
//     //     .iter()
//     //     .position(|h| h == "Class Ticker")
//     //     .ok_or("Column 'Class Ticker' not found")?;
//     // let cik_index = headers
//     //     .iter()
//     //     .position(|h| h == "CIK Number")
//     //     .ok_or("Column 'CIK Number' not found")?;

//     for result in reader.records() {
//         let record = result?;

//         for (col, header) in headers.iter().enumerate() {
//             record.get(col);
//         }

//         // TODO: Remove
//         println!("{:?}", record);

//         // if record.get(ticker_index) == Some(ticker_symbol.as_str()) {
//         //     if let Some(cik_str) = record.get(cik_index) {
//         //         println!("Ticker: {}, CIK: {} (fund)", ticker_symbol, cik_str);

//         //         let cik = Cik::from_str(cik_str)?;
//         //         result_cik = Some(cik);
//         //     }
//         // }
//     }

//     // TODO: Remove
//     Ok(vec![])

//     // Reporting File Number
//     // CIK Number
//     // Entity Name
//     // Entity Org Type
//     // Series ID
//     // Series Name
//     // Class ID
//     // Class Name
//     // Class Ticker
//     // Address_1
//     // Address_2
//     // City
//     // State
//     // Zip Code

// }
