"""Generate the static methodology page from configs/checker.yaml.

The generated file is committed so the served page works without JavaScript;
tests compare it with a fresh render so threshold copy cannot silently drift.
"""
from __future__ import annotations

from pathlib import Path

from checker.config import load_config

STATIC = Path(__file__).resolve().parent / "static"


def _pct(x: float, digits: int = 0) -> str:
    return f"{float(x) * 100:.{digits}f}%"


def _shell(title: str, description: str, active: str, content: str) -> str:
    methodology_active = ' aria-current="page"' if active == "methodology" else ""
    privacy_active = ' aria-current="page"' if active == "privacy" else ""
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} · Backtest Honesty Checker</title>
  <meta name="description" content="{description}">
  <script>
    try {{
      const savedTheme = localStorage.getItem("bhc-theme");
      if (savedTheme === "light" || savedTheme === "dark") document.documentElement.dataset.theme = savedTheme;
    }} catch {{}}
  </script>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 44 44%22%3E%3Crect width=%2244%22 height=%2244%22 rx=%2211%22 fill=%22%232456c7%22/%3E%3Cpath d=%22M11 25.5 18.5 32 33 13%22 fill=%22none%22 stroke=%22white%22 stroke-width=%225%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22/%3E%3C/svg%3E">
  <link rel="stylesheet" href="/static/styles.css">
  <script defer src="/static/app.js"></script>
</head>
<body>
  <a class="skip-link" href="#main">Skip to main content</a>
  <header class="site-header">
    <nav class="nav container" aria-label="Main navigation">
      <a class="brand" href="/" aria-label="Backtest Honesty Checker home">
        <svg class="brand-logo" viewBox="0 0 44 44" aria-hidden="true" focusable="false">
          <rect x="3" y="3" width="38" height="38" rx="11" fill="currentColor" opacity="0.14"></rect>
          <path d="M11 25.5 18.5 32 33 13" fill="none" stroke="currentColor" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"></path>
          <path d="M12 17h4m3 0h4m3 0h6" stroke="currentColor" stroke-width="3" stroke-linecap="round" opacity="0.62"></path>
        </svg>
        <span class="brand-text">Backtest <strong>Honesty Checker</strong></span>
      </a>
      <div class="nav-links">
        <a href="/methodology"{methodology_active}>Methodology</a>
        <a href="/privacy"{privacy_active}>Privacy</a>
        <button class="theme-toggle" type="button" data-theme-toggle aria-label="Switch to dark mode" aria-pressed="false">
          <span aria-hidden="true" class="theme-icon">☾</span><span class="theme-text">Dark</span>
        </button>
      </div>
    </nav>
  </header>
  <main id="main" class="container static-page">
{content}
  </main>
  <footer class="site-footer">
    <div class="container footer-grid">
      <span>Version <span data-app-version>–</span></span>
      <a href="https://github.com/Riyu-D1/quant-research">Open source</a>
      <a href="/methodology">Methodology</a>
      <a href="/privacy">Privacy</a>
      <strong>Not financial advice</strong>
    </div>
  </footer>
</body>
</html>
'''


def render_methodology(cfg: dict) -> str:
    t = cfg["thresholds"]
    costs = cfg["costs"]["asset_types"]["stocks"]
    status_table = '''
      <table class="method-table">
        <thead><tr><th>Status</th><th>Plain meaning</th><th>Score treatment</th></tr></thead>
        <tbody>
          <tr><td><strong>Pass</strong></td><td>This check did not cross its warning or failure threshold. It is not proof.</td><td>Full weight</td></tr>
          <tr><td><strong>Warn (“needs care”)</strong></td><td>The evidence is weak or concerning enough that it deserves a manual check.</td><td>Half weight</td></tr>
          <tr><td><strong>Not verified</strong></td><td>The checker does not have enough independent evidence. A person's claim alone is never a pass.</td><td>Half weight</td></tr>
          <tr><td><strong>Red flag</strong></td><td>The evidence crosses a serious threshold. This is a warning, not an accusation.</td><td>No credit; some failures cap the total score</td></tr>
        </tbody>
      </table>'''
    content = f'''
    <section class="page-hero">
      <p class="eyebrow">Methodology</p>
      <h1>Exactly what the seven checks do</h1>
      <p class="page-intro">A backtest is a rehearsal of trading rules on old data. It can look much better than real life because the person testing already knows what happened. This checker uses fixed public maths; no AI decides the score.</p>
    </section>

    <section class="panel" aria-labelledby="plain-words-title">
      <h2 id="plain-words-title">Plain words used in the report</h2>
      <dl class="glossary-grid">
        <div><dt>Backtest</dt><dd>A rehearsal of trading rules on historical data.</dd></div>
        <div><dt>Sharpe ratio</dt><dd>Return earned for each unit of ups and downs.</dd></div>
        <div><dt>Deflated Sharpe ratio</dt><dd>A confidence score after allowing for repeated attempts and non-normal returns.</dd></div>
        <div><dt>Information ratio</dt><dd>Market-beating return per unit of difference from the market.</dd></div>
        <div><dt>Worst fall</dt><dd>The largest peak-to-bottom loss, also called maximum drawdown.</dd></div>
        <div><dt>Variants tried</dt><dd>How many versions were tested before the shown one was chosen.</dd></div>
        <div><dt>Market annual return</dt><dd>The yearly return of the comparison market over the same days.</dd></div>
      </dl>
    </section>

    <section class="panel" aria-labelledby="status-title">
      <h2 id="status-title">What the statuses mean</h2>
      {status_table}
    </section>

    <section class="method-list" aria-label="The seven checks in detail">
      <article class="panel method-card">
        <h2>1. Compared with just holding the market</h2>
        <p><strong>What it asks:</strong> Is the result implausibly far ahead of a simple market investment over the same days?</p>
        <p><strong>How it is measured:</strong> The report compares after-cost annual return and information ratio with the benchmark. If no benchmark column is supplied, it downloads the Ken French broad US market total-return series. <strong>That benchmark is the broad US market, not the SPY fund.</strong></p>
        <ul>
          <li>Pass: information ratio below {t['market']['ir_warn']} and annual return below {_pct(t['market']['cagr_warn'])}.</li>
          <li>Needs care: information ratio at least {t['market']['ir_warn']} or annual return at least {_pct(t['market']['cagr_warn'])}.</li>
          <li>Red flag: information ratio at least {t['market']['ir_fail']} or annual return at least {_pct(t['market']['cagr_fail'])}.</li>
          <li>Not verified: no overlapping benchmark is available.</li>
        </ul>
        <p class="worked-example"><strong>Tiny example:</strong> if the market made 8% a year and the upload made 60% a year, the check warns because 60% is above the {_pct(t['market']['cagr_warn'])} warning line.</p>
      </article>

      <article class="panel method-card">
        <h2>2. Could luck explain it?</h2>
        <p><strong>What it asks:</strong> Could this be the lucky best version after many versions were tried?</p>
        <p><strong>How it is measured:</strong> The deflated Sharpe ratio adjusts the measured Sharpe for the number of variants, return length, skew, and kurtosis. The cross-trial Sharpe spread is fixed at {t['luck']['trial_sharpe_spread']} because only the final track is uploaded. If the number of variants is not given, {t['luck']['unknown_variants']} are assumed. The report also calculates a rough minimum track length from the measured Sharpe.</p>
        <ul>
          <li>Pass: deflated Sharpe confidence at least {_pct(t['luck']['dsr_pass'])}.</li>
          <li>Needs care: at least {_pct(t['luck']['dsr_warn'])} but below {_pct(t['luck']['dsr_pass'])}, or a pass on fewer than {t['luck']['min_days_floor']} return days.</li>
          <li>Red flag: below {_pct(t['luck']['dsr_warn'])}.</li>
          <li>Not verified: there is not enough variation to calculate the correction.</li>
        </ul>
        <p class="worked-example"><strong>Tiny example:</strong> the best of 1,000 coin-flip-like variants can look skilled in the past. The correction lowers confidence because so many variants had a chance to get lucky.</p>
      </article>

      <article class="panel method-card">
        <h2>3. Trading costs and turnover</h2>
        <p><strong>What it asks:</strong> Does the return survive realistic spread, slippage, fees, and turnover?</p>
        <p><strong>How it is measured:</strong> For ordinary shares the default model uses {costs['half_spread_bps']} basis points of half-spread plus {costs['slippage_bps']} basis points of slippage per side, and {costs['sell_fee_bps']} basis points as a sell fee. A basis point is one hundredth of one percent. Trade lists are costed trade by trade. Return/equity files use supplied daily turnover or the asset type's average turnover assumption.</p>
        <ul>
          <li>Pass: independently modelled costs stay below both warning lines.</li>
          <li>Needs care: costs remove at least {_pct(t['costs']['drag_warn_frac'])} of positive return, or annual turnover is at least {t['costs']['turnover_warn']}×.</li>
          <li>Red flag: costs remove at least {_pct(t['costs']['drag_fail_frac'])} of positive return or turn it negative, or annual turnover is at least {t['costs']['turnover_fail']}×.</li>
          <li>Not verified: the uploader merely says costs are included. That claim is never a full pass.</li>
        </ul>
        <p class="worked-example"><strong>Tiny example:</strong> if a record makes 10% before costs and realistic costs leave -1%, the check fails because the positive return did not survive costs.</p>
      </article>

      <article class="panel method-card">
        <h2>4. Enough history and trades</h2>
        <p><strong>What it asks:</strong> Is there enough evidence to make the statistics meaningful?</p>
        <p><strong>How it is measured:</strong> The check counts return days, years, and trades, and looks for stressed market weather such as the fixed 2020 and 2022 windows or a benchmark fall of at least {_pct(abs(t['sample_size']['stress_mdd']))}.</p>
        <ul>
          <li>Pass: no short-record problem or caution is present.</li>
          <li>Needs care: fewer than {t['sample_size']['days_warn']} return days, under {t['sample_size']['years_warn']} years, fewer than {t['sample_size']['trades_warn']} trades, or little market-stress coverage.</li>
          <li>Red flag: fewer than {t['sample_size']['days_fail']} return days or fewer than {t['sample_size']['trades_fail']} trades.</li>
          <li>Not verified: reserved for a file whose usable dated length cannot be established; malformed dates are normally rejected before scoring.</li>
        </ul>
        <p class="worked-example"><strong>Tiny example:</strong> forty good days can happen by chance in one calm month-and-a-half, so forty days fails the minimum evidence test.</p>
      </article>

      <article class="panel method-card">
        <h2>5. Too good to be true?</h2>
        <p><strong>What it asks:</strong> Is the curve unnaturally smooth or shaped like many small wins hiding rare large losses?</p>
        <p><strong>How it is measured:</strong> The check uses Sharpe ratio, worst fall, one-day autocorrelation, hit rate, skew, excess kurtosis, and a tail ratio comparing the average worst losses with a typical win. Autocorrelation means how closely one day's return copies the previous day.</p>
        <ul>
          <li>Sharpe warns at {t['too_good']['sharpe_warn']} and fails at {t['too_good']['sharpe_fail']}.</li>
          <li>Over a year or more, a worst fall above {_pct(t['too_good']['mdd_warn'], 1)} warns and above {_pct(t['too_good']['mdd_fail'], 1)} fails.</li>
          <li>Autocorrelation warns at {t['too_good']['autocorr_warn']} and fails at {t['too_good']['autocorr_fail']}.</li>
          <li>The tail-shape combination uses hit rate {t['too_good']['hit_rate_warn']}, tail ratio {t['too_good']['tail_ratio_warn']}/{t['too_good']['tail_ratio_fail']}, skew {t['too_good']['skew_warn']}/{t['too_good']['skew_fail']}, and kurtosis {t['too_good']['kurtosis_warn']}/{t['too_good']['kurtosis_fail']}.</li>
          <li>Not verified: reserved when there is too little varied data for the shape checks.</li>
        </ul>
        <p class="worked-example"><strong>Tiny example:</strong> 0.08% almost every day followed by one -6% day is not a smooth free lunch; it is a hidden-tail shape.</p>
      </article>

      <article class="panel method-card">
        <h2>6. Clean dates and values</h2>
        <p><strong>What it asks:</strong> Are the basic rows plausible enough that performance calculated from them can be trusted?</p>
        <p><strong>How it is measured:</strong> The check counts duplicate dates, future dates, missing stretches, weekend rows for weekday markets, repeated stale equity values, impossible one-day moves, and jumps that look like broken split adjustments.</p>
        <ul>
          <li>Any future date fails.</li>
          <li>Duplicate dates fail when they are more than {_pct(t['data_hygiene']['duplicate_fail_frac'], 1)} of rows.</li>
          <li>A missing stretch warns at {t['data_hygiene']['gap_warn_bdays']} business days and fails at {t['data_hygiene']['gap_fail_bdays']}.</li>
          <li>A repeated-value run warns at {t['data_hygiene']['stale_warn_run']} rows and fails at {t['data_hygiene']['stale_fail_run']} or when repeated rows are at least {_pct(t['data_hygiene']['stale_warn_frac'])}.</li>
          <li>Weekend rows fail when more than {_pct(t['data_hygiene']['weekend_fail_frac'], 1)} of rows in a weekday market.</li>
          <li>A one-day rise above {_pct(t['data_hygiene']['split_jump'])} followed by a reversal is treated as a serious broken-adjustment sign.</li>
        </ul>
        <p class="worked-example"><strong>Tiny example:</strong> if the same date appears three times, the checker cannot know which row is the real one, so the file needs repair before performance means much.</p>
      </article>

      <article class="panel method-card">
        <h2>7. Look-ahead hints in fills</h2>
        <p><strong>What it asks:</strong> Do the fills look impossible or too perfectly aligned with information that was not yet available?</p>
        <p><strong>How it is measured:</strong> If optional columns exist, the checker compares fill price with that day's high/low range, compares trade date with <code>data_start</code>, and counts exact same-day close fills after a signal. These are hints only because some honest rules deliberately trade at a close.</p>
        <ul>
          <li>Pass: no clear hint in the supplied fills.</li>
          <li>Needs care: any hint appears, or at least {_pct(t['lookahead']['close_fill_warn_frac'])} of fills are exactly at the close.</li>
          <li>Red flag: more than {_pct(t['lookahead']['bad_row_fail_frac'], 1)} of rows are impossible, or more than {_pct(t['lookahead']['same_day_close_fail_frac'])} are same-signal close fills.</li>
          <li>Not verified: no detailed trade list was supplied.</li>
        </ul>
        <p class="worked-example"><strong>Tiny example:</strong> a buy at 101 when the whole day's high was 100 is impossible in that data; either the fill or the price data is wrong.</p>
      </article>
    </section>

    <section class="panel" aria-labelledby="score-title">
      <h2 id="score-title">How the score becomes a verdict</h2>
      <p>The weights are market 15, luck 20, costs 15, sample size 15, too-good shape 15, data hygiene 15, and look-ahead hints 5. A pass gives full weight; a warning or not-verified status gives half; a red flag gives none. Some critical failures cap the total.</p>
      <ul>
        <li><strong>75–100: No red flags found</strong> — the checks found no clear problem. This is not proof.</li>
        <li><strong>45–74: Suspicious</strong> — important evidence is weak, missing, or inconsistent.</li>
        <li><strong>0–44: Serious red flags</strong> — the evidence cannot support the claim without much stronger proof. This is a warning, not an accusation.</li>
      </ul>
    </section>

    <section class="panel" aria-labelledby="limits-method-title">
      <h2 id="limits-method-title">Honest limitations</h2>
      <ul>
        <li>The checker cannot prove authenticity or intent.</li>
        <li>The default benchmark is broad US market total return, not SPY.</li>
        <li>The number of variants is self-reported; unknown means {t['luck']['unknown_variants']} are assumed.</li>
        <li>Cost schedules are broad averages, not a model of every broker, instrument, tax, borrow cost, or execution event.</li>
        <li>Trade lists do not include daily prices for open positions, so their reconstructed curve is approximate.</li>
        <li>Look-ahead evidence is hints only; many kinds of leakage cannot be inferred from a summary CSV.</li>
        <li>Leverage, derivatives margin, taxes, corporate actions, and exact execution timing are outside this version.</li>
        <li>A good strategy can look suspicious, and a careful invention can pass. The score is a screen, not a verdict of fact.</li>
      </ul>
    </section>

    <section class="panel" aria-labelledby="not-included-title">
      <h2 id="not-included-title">Not included yet</h2>
      <p><strong>Probability of backtest overfitting (PBO)</strong> is not implemented. It normally needs the performance of many tested variants, but the upload usually contains only the final chosen track. The site does not claim a PBO result.</p>
      <p>The reference is Bailey, Borwein, López de Prado &amp; Zhu (2017), “The Probability of Backtest Overfitting”, <em>Journal of Computational Finance</em> 20(4), DOI <a href="https://doi.org/10.21314/jcf.2016.322">10.21314/jcf.2016.322</a>.</p>
    </section>

    <section class="panel references" aria-labelledby="references-title">
      <h2 id="references-title">References used by the code</h2>
      <ol>
        <li>Bailey, D. H., &amp; López de Prado, M. (2014). “The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.” <em>Journal of Portfolio Management</em> 40(5), 94–107. DOI <a href="https://doi.org/10.3905/jpm.2014.40.5.094">10.3905/jpm.2014.40.5.094</a>.</li>
        <li>Bailey, D. H., &amp; López de Prado, M. (2012). “The Sharpe Ratio Efficient Frontier.” <em>Journal of Risk</em> 15(2), 3–44. DOI <a href="https://doi.org/10.21314/jor.2012.255">10.21314/jor.2012.255</a>.</li>
        <li>Harvey, C. R., Liu, Y., &amp; Zhu, H. (2016). “…and the Cross-Section of Expected Returns.” <em>Review of Financial Studies</em> 29(1), 5–68. DOI <a href="https://doi.org/10.1093/rfs/hhv059">10.1093/rfs/hhv059</a>.</li>
        <li>Bailey, D. H., Borwein, J. M., López de Prado, M., &amp; Zhu, Q. J. (2014). “Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance.” <em>Notices of the American Mathematical Society</em> 61(5), 458–471. DOI <a href="https://doi.org/10.1090/noti1105">10.1090/noti1105</a>.</li>
        <li>Getmansky, M., Lo, A. W., &amp; Makarov, I. (2004). “An Econometric Model of Serial Correlation and Illiquidity in Hedge Fund Returns.” <em>Journal of Financial Economics</em> 74(3), 529–609. DOI <a href="https://doi.org/10.1016/j.jfineco.2004.04.001">10.1016/j.jfineco.2004.04.001</a>.</li>
        <li>Lo, A. W. (2002). “The Statistics of Sharpe Ratios.” <em>Financial Analysts Journal</em> 58(4), 36–52. DOI <a href="https://doi.org/10.2469/faj.v58.n4.2453">10.2469/faj.v58.n4.2453</a>.</li>
        <li>Kenneth R. French Data Library, daily research factors. <a href="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html">Data library page</a>.</li>
      </ol>
    </section>
'''
    return _shell("Methodology", "Plain-English methodology for the seven fixed backtest evidence checks.", "methodology", content)


def render_privacy() -> str:
    content = '''
    <section class="page-hero">
      <p class="eyebrow">Privacy</p>
      <h1>What happens to your file</h1>
      <p class="page-intro">The short answer: the checker reads the CSV in memory, calculates the report, and does not save the upload. This page is written to match the code, not as a marketing claim.</p>
    </section>

    <section class="panel" aria-labelledby="privacy-facts-title">
      <h2 id="privacy-facts-title">The exact facts</h2>
      <div class="privacy-list">
        <article>
          <h3>Your CSV is not saved by the app</h3>
          <p>The upload is read as bytes in memory, parsed, checked, and discarded. The application code does not write uploaded rows, a copy of the CSV, or the report to a database or file.</p>
        </article>
        <article>
          <h3>Your filename is not sent</h3>
          <p>The browser may show the filename to you after you choose it, but the check request does not send it. It is not needed for the maths, and removing it keeps it out of request URLs and ordinary access logs.</p>
        </article>
        <article>
          <h3>No accounts, cookies, analytics, or trackers</h3>
          <p>The app has no sign-in, no account database, no analytics script, no advertising tracker, and no cookie banner because it sets no cookies.</p>
        </article>
        <article>
          <h3>One browser preference is stored on your device</h3>
          <p>If you use the light/dark button, that one choice is stored in your browser's localStorage under <code>bhc-theme</code>. Nothing about your file or report is stored there.</p>
        </article>
        <article>
          <h3>One public benchmark download may be needed</h3>
          <p>If your CSV does not include a benchmark column, the server may download the public Ken French daily market data file. That request contains none of your upload. The project's polite fetcher first checks the same public host's robots.txt rules; it still sends none of your upload. The public benchmark file may be cached in the server's normal cache directory so it is not downloaded repeatedly; uploaded data is never written there.</p>
        </article>
        <article>
          <h3>Error responses are deliberately limited</h3>
          <p>Validation errors can quote the small broken value back to you — for example an impossible date — so you can fix that row. Unexpected errors return a generic message without a stack trace or file contents.</p>
        </article>
        <article>
          <h3>Report downloads are your choice</h3>
          <p>The server does not save or share reports. If you choose “Download JSON”, the file is created in your browser and saved only where your browser puts downloads. “Print / save PDF” uses your browser's print dialog.</p>
        </article>
      </div>
    </section>

    <section class="panel" aria-labelledby="logs-title">
      <h2 id="logs-title">Logs and local running</h2>
      <p>This project is currently run locally by the user. A standard local web server access log can record the time, network address, route, and non-file options in the URL. It does not receive the CSV body or filename from this app. If you run the server yourself, you control those logs.</p>
    </section>

    <section class="panel" aria-labelledby="proof-title">
      <h2 id="proof-title">Where the proof lives</h2>
      <p>The privacy notes in <a href="https://github.com/Riyu-D1/quant-research/blob/product/backtest-checker/docs/CHECKER.md#privacy-proof-points">docs/CHECKER.md</a> link the claims to the implementation and tests. In particular, the test suite checks that upload processing performs no file write, that only the benchmark module has network access, that the filename field is absent, and that unexpected responses do not echo a unique uploaded marker.</p>
      <p>Relevant source files are <code>checker/app.py</code>, <code>checker/ingest.py</code>, <code>checker/benchmark.py</code>, and <code>tests/test_checker.py</code>.</p>
    </section>

    <section class="disclaimer panel">
      <h2>Not financial advice</h2>
      <p>This privacy page explains data handling only. The checker is evidence-checking software, not investment advice, and it never recommends what anyone should trade.</p>
    </section>
'''
    return _shell("Privacy", "Exactly how the Backtest Honesty Checker handles uploaded files and browser storage.", "privacy", content)


def write_static_pages() -> list[Path]:
    methodology = STATIC / "methodology.html"
    methodology.write_text(render_methodology(load_config()))
    privacy = STATIC / "privacy.html"
    privacy.write_text(render_privacy())
    return [methodology, privacy]


if __name__ == "__main__":
    for path in write_static_pages():
        print(path)
