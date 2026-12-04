# Product compliance memo — UK, paper-only bot, owner aged 16

Prepared 2026-12-03. **This is research, not legal advice.** It is a reading of public sources, not a decision by the FCA, a solicitor or a court. The boundary between factual information, investment advice and a financial promotion is fact-specific. Before charging anyone, marketing the project, forming a company, or publishing anything intended to persuade people to invest, Riyansh should ask a parent or guardian and a UK solicitor/compliance adviser. The FCA also has an authorisation/innovation contact route for firms.

## Short answer

The safest product shape is the one built here: **free, read-only, factual, static data about an unvalidated paper experiment**, with no personalised recommendations, no trading instructions, no copy-trading, no handling of other people's money, no broker links and no claims that returns will continue. Even then, the wording and context matter: a disclaimer does not make an otherwise promotional or misleading page compliant.

The following are **not viable without FCA authorisation or another lawful structure**, and are ruled out for this project:

- managing or trading other people's money;
- automatically copying the bot's trades into anyone else's account;
- selling stock-by-stock trading signals or recommendations framed as advice;
- personalised investment advice;
- marketing that promises or implies future returns.

## 1. The regulated-activity boundary

The starting point is the **general prohibition** in section 19 of the Financial Services and Markets Act 2000 (FSMA): a person may not carry on a regulated activity in the UK unless authorised or exempt. Section 22 says an activity is regulated when it is a specified kind of activity carried on **by way of business** in relation to specified investments. Sources: [FSMA s19](https://www.legislation.gov.uk/ukpga/2000/8/part/II/crossheading/the-general-prohibition), [FSMA s22](https://www.legislation.gov.uk/ukpga/2000/8/section/22).

Do not read "advice" as only one-to-one personalised advice. For an unauthorised person the statutory wording is broader: stock- or investment-specific recommendations can be regulated even when sent to a group, as the trading-signals case below shows.

The Regulated Activities Order (RAO) is especially relevant:

- **Advising on investments** — RAO article 53 covers advice to an investor or potential investor on the merits of buying, selling, holding or otherwise dealing in a **particular investment**. Source: [RAO art. 53](https://www.legislation.gov.uk/uksi/2001/544/article/53).
- **Managing investments** — RAO article 37 covers managing assets belonging to another person with discretion. Source: [RAO art. 37](https://www.legislation.gov.uk/uksi/2001/544/article/37).
- **Arranging deals** — RAO article 25 covers making arrangements for another person to buy or sell particular investments, or arrangements with a view to that happening. Source: [RAO art. 25](https://www.legislation.gov.uk/uksi/2001/544/article/25).
- **Dealing** — buying or selling investments as principal or agent can also be regulated; see, for example, [RAO art. 14](https://www.legislation.gov.uk/uksi/2001/544/article/14).

The FCA's investment-manager authorisation page lists the permissions commonly needed for portfolio management, including advising, arranging, dealing, managing investments and possibly controlling/holding client money. Source: [FCA, investment managers](https://www.fca.org.uk/firms/authorisation/wholesale-markets/investment-managers).

### Copy-trading and bots-as-a-service

The FCA says copy trading is **portfolio or investment management** where trades are automatically executed without clear manual input from the account holder; setting the amount or loss limit does not change that characterisation. Source: [FCA, copy trading](https://www.fca.org.uk/firms/copy-trading). Therefore "connect your broker and my bot trades for you" is not a compliant unpaid side-project; it is a regulated service and is ruled out.

### Trading signals

This is not a loophole. In the 24HR Trading Academy case, the High Court found that paid WhatsApp trading signals containing recommendations about particular CFDs were unlawful investment advice, and that encouraging consumers to use partner brokers was also financial promotion and arranging. The FCA restitution order exceeded £530,000. Source: [FCA press release, 25 March 2021](https://www.fca.org.uk/news/press-releases/high-court-finds-24hr-trading-academy-unlawfully-advised-investments-and-unlawfully-promoted-cfd). Selling stock picks, entry/exit instructions, "copy these trades", or signals framed as advice is therefore ruled out.

## 2. What an educational or data product can say

FCA PERG 8.28 distinguishes information from advice: information is statements of fact or figures; advice involves an opinion or recommendation about a course of action. Purely factual information does not become regulated advice merely because a user considers it when making their own decision. However, information can become advice when accompanied by a value judgment, or when a selection process itself is likely to influence the user's decision. Examples of information include price listings, company news, explanations and league tables compiled from set published criteria. Source: [FCA PERG 8.28](https://handbook.fca.org.uk/handbook/perg8/perg8s29).

PERG 8.26 says generic or general advice is not article-53 advice, but particular investments are different; generic material can still be a financial promotion. Source: [FCA PERG 8.26](https://handbook.fca.org.uk/handbook/perg8/perg8s27).

For this project, lower-risk content is therefore:

- neutral historical facts: the paper book's dated curve, drawdown, costs, number of net simulated trades, configuration hash and data freshness;
- explanations of how the experiment works and what "paper-only/unvalidated" means;
- education about backtesting, overfitting, costs and point-in-time data;
- code and research methodology.

Higher-risk content to avoid:

- "buy", "sell", "copy", "follow" or "use this bot" calls to action;
- stock-by-stock current holdings published as instructions or signals;
- broker affiliate links or sign-up prompts;
- selective performance advertising or implications that SPY outperformance is likely;
- "expected returns", "profit", "beat the market", or testimonials framed as investment persuasion;
- personalised answers about what a user should buy, sell or hold.

A factual API can still become part of regulated advice or a financial promotion depending on presentation and use. The sources do not give a bright-line safe harbour for publishing a trading bot's scorecard; that is an uncertainty Riyansh should raise with an adviser before marketing it beyond a neutral research artifact.

## 3. Financial-promotion rules

Section 21 FSMA prohibits a person, in the course of business, from communicating an invitation or inducement to engage in investment activity unless the person is authorised, the content is approved by an appropriately permitted authorised person, or an exemption applies. It can apply to overseas-originating communications capable of having an effect in the UK. Source: [FSMA s21](https://www.legislation.gov.uk/ukpga/2000/8/section/21/data.xht). Breach is a criminal offence under [FSMA s25](https://www.legislation.gov.uk/ukpga/2000/8/section/25).

The FCA says financial promotions can include websites, emails, brochures and social-media posts, and must be fair, clear and not misleading. Source: [FCA, approving financial promotions](https://www.fca.org.uk/firms/financial-promotions-and-adverts/approving-financial-promotions). Its social-media guidance says promotions across channels must be fair, clear, not misleading, balanced, and understandable; unauthorised promoters may commit a criminal offence. Source: [FCA FG24/1](https://www.fca.org.uk/publications/finalised-guidance/fg24-1-finalised-guidance-financial-promotions-social-media).

PERG 8.4 uses an objective test: whether the communication is intended and appears to persuade or incite investment activity. A communication with no persuasion or incitement is not an invitation or inducement under that guidance. Source: [FCA PERG 8.4](https://handbook.fca.org.uk/handbook/perg8/perg8s4). This is why the product must not use performance as a hook to attract investors or signal buyers.

## 4. Age, contracts, companies and platform accounts

Riyansh is 16. **The exact nation in the UK matters.**

- In England and Wales, full age is 18 under the [Family Law Reform Act 1969 s1](https://www.legislation.gov.uk/ukpga/1969/46/section/1). A House of Commons Library briefing summarises the general position that under-18 contracts are limited/voidable except for necessaries and some beneficial contracts; the detailed common-law position is fact-specific. Source: [House of Commons Library, age-related legislation](https://researchbriefings.files.parliament.uk/documents/SN07032/SN07032.pdf). The [Minors' Contracts Act 1987](https://www.legislation.gov.uk/ukpga/1987/13) also allows restitution where a contract is unenforceable because the person was a minor.
- In Scotland, the [Age of Legal Capacity (Scotland) Act 1991 s1](https://www.legislation.gov.uk/ukpga/1991/50/section/1) says a person of or over 16 generally has legal capacity to enter into a transaction. That does not override stricter platform terms or financial-services law.
- If Riyansh is in Northern Ireland, or it is unclear which law applies, do not guess: ask a parent/guardian and adviser.

A company director must be at least 16, but directors are legally responsible for running the company and filings. Sources: [Companies Act 2006 s157](https://www.legislation.gov.uk/ukpga/2006/46/section/157), [GOV.UK, appoint directors](https://www.gov.uk/limited-company-formation/appoint-directors-and-company-secretaries). Being allowed to be a director does not make a regulated financial business lawful, does not remove FCA requirements, and makes some personal information public.

Platform terms are separate from company law:

- **Stripe**: current general terms say only people 13+ may open an account, but if the user or representative is under 18 (or under the local age of majority), the account must add an adult representative who agrees to be responsible and liable. Source: [Stripe Services Agreement, General Terms s1.2(b)](https://stripe.com/gb/legal/ssa).
- **PayPal UK**: an individual must be at least 18 and have full legal capacity. Source: [PayPal UK User Agreement](https://www.paypal.com/uk/legalhub/paypal/useragreement-full?locale.x=en_gb).
- **Google Play Console**: the user must be at least 18. Sources: [Play Console Terms](https://play.google/console/terms-of-service/), [Play Console help](https://support.google.com/googleplay/android-developer/answer/6112435?hl=en).
- **Apple Developer Program**: enrollment requires the legal age of majority in the user's region; organisations must be legal entities able to contract. Source: [Apple program enrollment](https://developer.apple.com/help/account/membership/program-enrollment/). Apple's free developer registration has a lower minimum in some places, but that is not the paid distribution program; do not treat them as the same.
- **GitHub Sponsors**: a developer over 13 but under 18 can give and receive sponsorship only if Stripe can collect verification information from their legal guardian. The terms also prohibit raising funds involving the purchase or sale of securities or investment offers. Source: [GitHub Sponsors Additional Terms](https://docs.github.com/en/site-policy/github-terms/github-sponsors-additional-terms).

**Parent/guardian involvement needed in practice:** before any payment account, paid app-store account, company formation, sponsorship payout, or contract. The adult may need to be the contractual representative and may be liable. A parent should not just lend their name without understanding and controlling the account.

## 5. Privacy and email marketing

If a newsletter or product collects email addresses, UK GDPR and PECR apply. For electronic-mail marketing, the ICO says consent is generally required unless the narrow existing-customer soft opt-in applies, the sender must not hide its identity, and every message must offer a valid opt-out. Source: [ICO electronic mail marketing](https://ico.org.uk/for-organisations/direct-marketing-and-privacy-and-electronic-communications/guide-to-pecr/electronic-and-telephone-marketing/electronic-mail-marketing). If an online service is offered directly to children and consent is the lawful basis, UK GDPR article 8 uses age 13 for child consent; younger children need parental authorisation. Source: [ICO on article 8](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/childrens-information/children-and-the-uk-gdpr-old/what-are-the-rules-about-an-iss-and-consent/?search=13). The first step recommended in the monetisation memo avoids collecting any personal data.

## 6. Practical rules for this repository's API

The static API should continue to:

1. publish only neutral historical scorecard data already visible in the public dashboard;
2. label every response `UNVALIDATED paper results, not advice` and explain that paper performance does not predict future results;
3. omit account ids, order ids, credentials, live positions and personalised/current trade instructions;
4. avoid performance advertising, broker links, sign-up prompts and return projections;
5. keep the data free while the evidence is unvalidated.

Before changing any of those boundaries, Riyansh should stop and ask a parent/guardian plus a qualified UK adviser whether the new wording or product crosses the advice, arranging, managing or financial-promotion perimeter.
