"""Domain-specific dataset fetchers for Companion A (Supervised/TS) and Companion B (Unsupervised/DR)."""

from __future__ import annotations

from shared.data.base import DatasetFetcher


class InsuranceCustomerFetcher(DatasetFetcher):
    """02c Project: Spanish auto insurance customer classification (Soriano et al., 2024)."""

    @property
    def domain(self) -> str:
        return "insurance"

    @property
    def filenames(self) -> tuple[str, ...]:
        return ("BBDD_V7_SINCO_SoftImputer.csv",)


class HurricaneLossFetcher(DatasetFetcher):
    """03c Project: Parametric insurance hurricane loss prediction (Kingston Hotel cat bond)."""

    @property
    def domain(self) -> str:
        return "hurricanes"

    @property
    def filenames(self) -> tuple[str, ...]:
        return ("stochastic_catalogue.csv", "elt_singleasset_KingstonHotel.csv")


class TimeSeriesFetcher(DatasetFetcher):
    """08a-08d: Time series preprocessing, smoothing, ARIMA/SARIMAX, and AQUAWISE water demand."""

    @property
    def domain(self) -> str:
        return "timeseries"

    @property
    def filenames(self) -> tuple[str, ...]:
        return (
            "AirPassengers.csv",
            "Riverc.csv",
            "google.csv",
            "msft_aapl.csv",
            "nyse.csv",
            "sp500.csv",
            "stock_data.csv",
            "meter_data_test.csv",
            "Exh_mvar.xlsx",
            "Lengths.xlsx",
            "PORTFOLIO_INVESTMENT.xls",
            "READINGS.xls",
        )


class ClusteringFetcher(DatasetFetcher):
    """04-06b (Companion B): Customer segmentation, sales over time, absenteeism, and AI call."""

    @property
    def domain(self) -> str:
        return "clustering"

    @property
    def filenames(self) -> tuple[str, ...]:
        return (
            "Mall_Customers.csv",
            "segmentation_data.csv",
            "store_sales_over_time.csv",
            "Absenteeism_at_work.csv",
            "analisis.csv",
            "2025_Call_for_AI_proposals.pdf",
        )


class DimensionalityReductionFetcher(DatasetFetcher):
    """07-07b (Companion B): MNIST and student performance datasets for PCA/NMF/SVD/t-SNE."""

    @property
    def domain(self) -> str:
        return "dimred"

    @property
    def filenames(self) -> tuple[str, ...]:
        return (
            "mnist-original.mat",
            "student-mat.csv",
            "student-por.csv",
        )


FETCHERS: dict[str, DatasetFetcher] = {
    f.domain: f
    for f in (
        InsuranceCustomerFetcher(),
        HurricaneLossFetcher(),
        TimeSeriesFetcher(),
        ClusteringFetcher(),
        DimensionalityReductionFetcher(),
    )
}
