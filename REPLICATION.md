# Replicating the paper

    pip install -r requirements.txt statsmodels matplotlib
    cd src
    python build_quarterly.py      # data/processed/panel_quarterly.csv
    python analysis.py             # unit roots, cointegration, DOLS
    python robustness.py           # bounds tests, trend and break checks
    python placebo_inference.py    # placebo p-values, DOLS and differences (about 5 minutes)
    python ecm.py                  # placebo version of the joint bounds test
    python ecm_sensitivity.py      # Table 2 and Figure 2 (about 2 minutes)
    python diagnostics.py          # residual and stability checks (Section 5.4)
    python robust_lags.py          # Table 3 and the Gregory-Hansen simulation (about 1 minute)
    python namozov_spec.py         # extra check, not reported in the paper
    python joint_test.py           # joint test of the 22 models, power (about 2 minutes)
    python bilateral.py            # Table 4 (about 1 minute)
    python cross_country.py        # Table 5, 82 countries
    python cross_country_checks.py # Table 5, wrong-country placebo and power (about 2 minutes)
    python fig3_cross_country.py   # Figure 3
    python figures.py

All simulations are seeded. Results are written to `results/`, figures to `figures/`.

## Data: `data/official/`, taken from the publishers on 23 December 2026

| File | Source |
|---|---|
| `cbu_bop_standard_2026-09-29.csv` | Central Bank of Uzbekistan, balance of payments, standard presentation, https://cbu.uz/en/statistics/bop/4616923/ (Excel SHA-256 0624d293525c7b4fd9706e4069f7ed08fe7aed8637abd7bd057813d9dacf3c31), rows 226, 373 and 1125, million US dollars |
| `bruegel_uz_reer_monthly.csv` | Bruegel REER database, version of 19 December 2026, REER_120_UZ and NEER_120_UZ |
| `prices_quarterly.csv` | FRED CCUSMA02RUM618N, DCOILBRENTEU and CPIAUCNS; World Bank Pink Sheet gold; quarterly means of monthly means |
| `wb_panel_annual.csv` | World Bank, release of 16 December 2026: PX.REX.REER, BX.TRF.PWKR.CD.DT, BX.TRF.PWKR.DT.GD.ZS, 1980-2025; countries with 25 or more overlapping years |
| `wb_uzbekistan_sectors.csv` | World Bank: NV.SRV.TOTL.ZS, NV.IND.MANF.ZS, NV.AGR.TOTL.ZS, NV.IND.TOTL.ZS, NE.EXP.GNFS.ZS |
| `imf_cpi_monthly.csv`, `imf_fx_monthly.csv` | IMF CPI (PCPI_IX) and IFS (ENDA_XDC_USD_RATE) through DBnomics. The Kazakh CPI has an unspliced base change in January 2020 and is not used |
| `bis_cpi_russia_monthly.csv` | BIS long CPI series M.RU.628 through DBnomics |

Values are rounded to two or three decimals. Of the older files in `data/raw/`, the paper uses only the Central Bank exchange rates (Table 4) and US consumer prices (Table 5).

Remittances = compensation of employees (credit) + personal transfers (credit), which equals the World Bank series BX.TRF.PWKR.CD.DT in every year from 2008 to 2025.
