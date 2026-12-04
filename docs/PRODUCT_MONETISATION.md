# Monetisation memo — legal, realistic options for a 16-year-old with a paper-only bot

Prepared 2026-12-03. This memo applies `docs/PRODUCT_COMPLIANCE.md`. It is not legal, tax or investment advice. Expected income is **unknown** throughout: there is no audience, sales history or validated live edge here, and inventing numbers would be dishonest.

## Constraints that do not move

- The bot is **paper-only and unvalidated**. It needs at least 6 months of live paper results beating SPY after costs, with drawdown no worse than SPY's, before anyone should even discuss relying on its performance. That evidence does **not** make regulated activity legal; it only reduces the risk of making misleading factual claims.
- No managing other people's money.
- No copy-trading into other people's accounts.
- No selling stock-by-stock signals framed as advice.
- No promising or implying future returns.
- No paid hosting, domain, ads or payment setup without Riyansh's explicit yes and a parent/guardian reviewing the contract.

## Options

| option | legal position now | effort | expected income | direct costs | main risks |
|---|---|---:|---|---|---|
| Educational dashboard or newsletter, no personalised advice | Lower risk if it stays factual/generic and non-promotional. A newsletter adds UK GDPR/PECR duties. Performance must not be used as investment persuasion. | Low for the existing dashboard; medium for a good newsletter | Unknown; no audience or conversion evidence | £0 if published on the existing GitHub Pages site and no email list is collected. Newsletter platform/payment fees are provider-specific and not yet costed because none is chosen. | Accidental financial promotion; misleading performance framing; email consent/unsubscribe duties; audience never materialises. |
| Open-source project plus sponsorship | Generally compatible if sponsorship is for code/research, not an investment offer. GitHub Sponsors allows a 13-17-year-old only if Stripe can collect legal-guardian verification, and its terms prohibit securities/investment offers. | Low to write the project up; medium to maintain it well enough for sponsors | Unknown; sponsorship depends on reputation and users, not merely publishing code | £0 to keep the repository public. Receiving payouts needs a payment account and parent/guardian involvement under the platform/processor terms. | No income; sponsor expectations; accidental implication that sponsors are investing in returns; tax/record-keeping. |
| Sell tooling or templates | Potentially lawful when the product is software/education (for example backtest templates, point-in-time data examples, dashboards), not recommendations or execution. The boundary becomes risky if templates are marketed as a way to copy profitable trades. Digital sales also carry consumer-law duties. | Medium/high: packaging, documentation, support and refunds | Unknown; no demand evidence | Can start at £0 as open-source templates. A paid version needs payment/platform contracts; fees depend on the provider and are unknown until one is chosen. UK digital-content rules include pre-contract information and cancellation/refund rules. | Product is really advice or arranging in substance; consumer refunds; support burden; platform age rules; intellectual-property leakage. |
| Data/analytics API for other bot-builders | Neutral historical data is lower risk. Marketing it as an input to profitable trading increases the advice/financial-promotion risk. Current data is also too thin to be valuable: one unvalidated paper book with little history. | Medium for documentation; high for authentication, quotas, billing and support if dynamic | Unknown; no evidence anyone would pay | The static v1 API is £0 on the public repo. A commercial dynamic API would need paid or tightly limited infrastructure, terms, abuse controls and possibly privacy controls. Exact cost is provider-specific and should be costed only if Riyansh explicitly chooses that step. | Financial-promotion/advice boundary; abuse/scraping; uptime/support promises; GitHub Pages is not meant to be a commercial SaaS host. |
| Paid learning content | Possible if it teaches generic concepts (overfitting, costs, point-in-time data, paper-trading discipline) and does not tell people what to buy or sell. | High: writing/recording, editing, exercises, updates | Unknown; no audience evidence | Can begin free on GitHub. Paid course platforms and payment accounts have provider-specific fees and age terms; not costed because no provider is chosen. | Crossing into advice; misleading “how I beat the market” framing; refunds; safeguarding/privacy if interacting with other minors. |
| Bots-as-a-service without touching client money | **Not acceptable in the copy-trading form.** The FCA treats automatic execution of another person's trades as portfolio/investment management even if the service never holds the money. A manual-alert version is effectively signals/advice and is also ruled out. | High compliance burden | Unknown | Not costed: do not build. | FCA authorisation perimeter, financial promotion, arranging deals, consumer losses, enforcement. |
| Portfolio value for jobs and university | Low risk and lawful when presented honestly as research engineering, not as proof of investment skill. This is not direct monetisation. | Low/medium: a clear case study, demo and tests already mostly exist | No direct income. Indirect value is unknown but plausibly more realistic than near-term product revenue | £0 | Overclaiming; embarrassing unvalidated performance; exposing sensitive infrastructure or secrets. Use the same neutral language as the API. |

Sources for the platform/hosting constraints: [GitHub Sponsors terms](https://docs.github.com/en/site-policy/github-terms/github-sponsors-additional-terms), [Stripe Services Agreement](https://stripe.com/gb/legal/ssa), [GOV.UK online/digital selling rules](https://www.gov.uk/online-and-distance-selling-for-businesses/online-selling), [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits), and [GitHub Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage). GitHub Actions is free for standard hosted runners in public repositories. GitHub Pages has a 1 GB published-site limit and a soft 100 GB/month bandwidth limit, and is not intended primarily as an online-business or SaaS host.


## Tax and record-keeping

Money received through sponsorship, sales or advertising is not separate from tax just because Riyansh is 16. HMRC says the trading allowance can exempt up to £1,000 of annual gross trading/miscellaneous income in some circumstances, but records must still be kept and there are cases where Self Assessment is still required. Source: [GOV.UK tax-free allowances on property and trading income](https://www.gov.uk/guidance/tax-free-allowances-on-property-and-trading-income). Before receiving payouts, a parent/guardian should help check the current HMRC rules and keep a simple ledger of income and costs.

## Recommendation: one first step

**Publish the free static read-only API plus a plain-English educational case study, and stop there for now.** It is free, reversible, does not collect personal data, does not need a payment contract, and does not require anyone to act on the output. The case study should explain what was built, what was measured, why the result is unvalidated, and what a student learned about point-in-time data, costs and online learning. It should not invite readers to copy trades or use the bot commercially.

If Riyansh wants a monetisation experiment after that, the least risky candidate is **open-source sponsorship for the engineering work**, but only after a parent/guardian reviews the Stripe/GitHub terms and only with wording such as “support open-source research tooling”, never “invest in the bot” or “get profitable signals”. Expected income remains unknown.

## What must wait

Until there are **6 months of validated live paper results** (and even then only after legal advice):

- charging for a dashboard, API or newsletter whose value proposition depends on the bot's performance;
- marketing any analytics product as useful for trading decisions;
- using the live paper record in advertisements, paid sales pages or performance comparisons intended to win customers;
- paid learning content that uses the bot's record as evidence that the method works.

Some things do not become acceptable merely because the record improves: managing money, automatic copy-trading, arranged execution and selling personalised or stock-specific signals would still need the correct FCA authorisation/structure and should remain ruled out for this project.

## Dynamic API decision

No dynamic endpoint is genuinely needed for v1. The scorecard changes at most a few times per trading day, the data is small, and it is public anyway, so static JSON is simpler, cheaper and safer. If a future commercial API ever needs authentication or per-customer quotas, it should be designed then with explicit abuse limits, logging minimisation, terms and provider-specific costs. It should not be built now.
