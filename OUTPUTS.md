# Output Reference

The pipeline produces CSV files and figures under the configured output root.

## Design and data audit

- `sample_and_design_audit.csv`
- `risk_proxy_alignment.csv`
- `gold_macro_dataset_corrected.csv`
- `model_data_after_past_only_standardisation.csv`

## Forecast results

- `forecast_metrics_with_benchmarks.csv`
- `forecast_comparison_tests.csv`
- `daily_forecasts_<MODEL>.csv`
- `daily_dma_forecasts_and_probabilities.csv`
- `daily_forecast_comparison_with_smearing.csv`
- `smearing_forecast_calibration.csv`

## Portfolio results

- `portfolio_input_corrected.csv`
- `portfolio_performance_corrected.csv`
- `strategy_daily_self_financing.csv`
- `weight_saturation_diagnostics_long.csv`
- `implementation_shortfall_corrected.csv`
- `implementation_shortfall_daily_corrected.csv`

## Robustness results

- `portfolio_adjustment_robustness_corrected.csv`
- `target_volatility_sensitivity_corrected.csv`
- `market_impact_sensitivity_corrected.csv`
- `transaction_cost_breakeven_grid_corrected.csv`
- `transaction_cost_breakeven_summary_corrected.csv`
- `delayed_signal_robustness.csv`
- `subsample_forecast_metrics_corrected.csv`
- `subsample_strategy_performance_corrected.csv`
- `subsample_coverage_audit.csv`
- `portfolio_pairwise_block_bootstrap.csv`

## Optional outputs

The following appear only when the corresponding option is enabled:

- `gpr_*`
- `rolling_window_sensitivity.csv`
- `dma_parameter_sensitivity.csv`
- `smearing_window_sensitivity.csv`
- additional risk-proxy output folders
