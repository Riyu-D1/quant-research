"""Plain-English check explanations.

The report API carries this copy so the web page, JSON consumers, and tests all
use one source of truth. These lines explain evidence quality only; they must
never tell anyone what to trade.
"""

STATUSES = ("pass", "warn", "not_verified", "fail")

GUIDANCE: dict[str, dict[str, dict[str, str]]] = {
    "market": {
        "pass": {
            "meaning": "The result is not implausibly far ahead of simply holding the broad market over the same days.",
            "fix": "No correction is needed. Keep the same benchmark period with the file so the comparison stays clear.",
        },
        "warn": {
            "meaning": "The market-beating performance is unusually strong, so the claim needs stronger supporting evidence.",
            "fix": "Check that the dates and benchmark are correct, then upload the full record and the exact number of variants tried.",
        },
        "not_verified": {
            "meaning": "There was no usable overlapping market series, so this comparison could not be checked.",
            "fix": "Add a benchmark or benchmark_return column for the same dates, or try again when the public market series is available.",
        },
        "fail": {
            "meaning": "The performance is so far beyond the market that the maths treats it as a serious evidence problem.",
            "fix": "Check for leverage, survivor bias, look-ahead, wrong dates, or a mismatched benchmark, then re-run with corrected data.",
        },
    },
    "luck": {
        "pass": {
            "meaning": "After the stated allowance for repeated tries, the result does not look like only the lucky best variant.",
            "fix": "No correction is needed. Keep reporting the real number of variants rather than only the winning one.",
        },
        "warn": {
            "meaning": "Luck after repeated tries is still a plausible part of the result.",
            "fix": "Test the chosen version once on data that was not used while developing it, and report that separate result.",
        },
        "not_verified": {
            "meaning": "The returns do not provide enough normal variation for the luck correction to be calculated.",
            "fix": "Upload a longer daily returns series with realistic ups and downs and enter how many variants were tried.",
        },
        "fail": {
            "meaning": "The result is consistent with picking the luckiest of many variants rather than a repeatable edge.",
            "fix": "Do not rely on the optimized record by itself; re-test the final rules once on untouched data.",
        },
    },
    "costs": {
        "pass": {
            "meaning": "The return still holds up after the fixed spread, slippage, fee, and turnover model is applied.",
            "fix": "No correction is needed. A trade list with real fees would make this evidence stronger.",
        },
        "warn": {
            "meaning": "Costs or turnover are large enough to change the result materially.",
            "fix": "Re-run the backtest with the broker's real spread, slippage, commissions, and fees, or upload a trade list.",
        },
        "not_verified": {
            "meaning": "The file says costs are included, but the checker cannot independently prove what was included.",
            "fix": "Upload daily turnover or a trade list with fees, or provide a version calculated before costs so the model can compare both.",
        },
        "fail": {
            "meaning": "Realistic costs remove most of the positive return, or the turnover is extremely high.",
            "fix": "Recalculate the record net of realistic costs before comparing it; do not treat the gross curve as spendable performance.",
        },
    },
    "sample_size": {
        "pass": {
            "meaning": "The record is long enough for the basic statistics to have some meaning, although it is still not proof.",
            "fix": "No correction is needed. Keep extending the record forward without changing the rules.",
        },
        "warn": {
            "meaning": "The record is short or does not cover much different market weather, so it is weak evidence.",
            "fix": "Upload a longer history that includes stressed markets, or keep a untouched forward record before trusting it.",
        },
        "not_verified": {
            "meaning": "The amount of usable history could not be established.",
            "fix": "Upload one dated row per day so the length of the record can be counted correctly.",
        },
        "fail": {
            "meaning": "The record is far too short to support the performance claim on its own.",
            "fix": "Provide a much longer record, or wait for a separate forward record instead of reading much into these few rows.",
        },
    },
    "too_good": {
        "pass": {
            "meaning": "The return shape does not show a strong unnatural-smoothness or hidden-tail-risk sign.",
            "fix": "No correction is needed. Keep the daily values exact rather than rounding or smoothing them.",
        },
        "warn": {
            "meaning": "Part of the return shape looks unusually smooth or concentrated in rare large losses.",
            "fix": "Check how positions were valued, include real trading costs, and show how the record behaved on its worst days.",
        },
        "not_verified": {
            "meaning": "There is not enough varied daily data for the shape checks to mean much.",
            "fix": "Upload a longer series of unrounded daily returns or equity values.",
        },
        "fail": {
            "meaning": "The curve has strong signs of smoothing, hidden tail risk, or performance that is too clean for ordinary daily trading.",
            "fix": "Rebuild the record from actual daily market prices and trades, then report the real losing days instead of smoothing them away.",
        },
    },
    "data_hygiene": {
        "pass": {
            "meaning": "The dates and values pass the basic cleanliness checks.",
            "fix": "No correction is needed. Keep one row per trading day in date order.",
        },
        "warn": {
            "meaning": "Some dates or values look inconsistent enough that parts of the file need a manual check.",
            "fix": "Correct duplicate, missing, repeated, weekend, or implausibly large rows using the original source data.",
        },
        "not_verified": {
            "meaning": "The file does not provide enough usable dated values for the cleanliness checks.",
            "fix": "Upload valid dates in YYYY-MM-DD format and numeric daily values in the documented columns.",
        },
        "fail": {
            "meaning": "The data itself has serious errors, so performance calculated from it is not dependable.",
            "fix": "Remove future and duplicate rows, repair gaps and split-adjustment errors, and rebuild the file from point-in-time source data.",
        },
    },
    "lookahead": {
        "pass": {
            "meaning": "No clear impossible fill or same-close hint was found in the fills that were supplied.",
            "fix": "No correction is needed. Keep high, low, close, and signal-time columns when they are available.",
        },
        "warn": {
            "meaning": "Some fill patterns could be honest, but they could also come from using information too early.",
            "fix": "Add high, low, close, signal_date, and data_start columns, and document exactly when each trade decision was made.",
        },
        "not_verified": {
            "meaning": "There were no usable trade fills with enough detail for this check.",
            "fix": "Upload a trade list, ideally with high, low, close, signal_date, and data_start columns.",
        },
        "fail": {
            "meaning": "Many fills look impossible or appear to use the same closing price that generated the signal.",
            "fix": "Correct the execution timing and data-availability rules, then re-run the backtest without same-close information.",
        },
    },
}


def guidance_for(check_id: str, status: str) -> dict[str, str]:
    try:
        return GUIDANCE[check_id][status]
    except KeyError as exc:
        raise KeyError(f"Missing report guidance for {check_id}/{status}") from exc
