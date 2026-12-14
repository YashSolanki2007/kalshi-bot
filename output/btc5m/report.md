# Five-minute BTC market-making replay

**All 42 tested configurations lost money across 1,110 Polymarket.com BTC Up/Down markets.** At the 4¢ target spread and 250 ms order delay, quoting off the Chainlink model lost 2.92¢ per filled share. Adding five-second trade VWAP produced virtually the same loss per share. Signed flow improved the result modestly, and widening the side facing the pressure mainly reduced trading volume.

## What the replay used

The sample covers August 18–21, 2026 UTC. PMData provided historical order book messages, aggressor-side prints, Chainlink BTC/USD spot and 60-second TWAP reports, and recorded market outcomes. Of 1,152 scheduled markets, 38 had no usable Up trade records and four lacked a usable opening reference. The 4¢ baseline traded in 1,109 of the 1,110 replayed markets. Among replayed markets with usable archived TWAP endpoints, the endpoint comparison agreed with the recorded outcome in 1,024 of 1,028 cases. All P&L uses the recorded outcome. These data cover Polymarket.com and its Chainlink contract. [PMData archive and schema](https://huggingface.co/datasets/mileswangs/polymarket-btc-updown-5m-orderbook-tick-data) · [Polymarket 60-second settlement rule](https://docs.polymarket.com/changelog/predictions#:~:text=5-minute%20crypto%20markets%20moved%20to%20a%2060-second%20Chainlink%20TWAP)

## Quoting rules

- Every second, estimate the probability that the closing 60-second TWAP beats the published opening reference. Hold recent volatility fixed for that calculation using 15 minutes of trailing five-second Chainlink price changes. Once the final minute starts, include the already observed part of the average. The model and signals use receipt timestamps.
- Set the quote center to fair value plus any signal adjustment, minus **0.15¢ per net long Up share**. Place the bid and ask half the target spread below and above the center. At 50¢ fair value and zero inventory, the 4¢ setting starts at **48¢ bid / 52¢ ask**. Round outward to the cent, cap prices on the passive side of the observed book, and reject a new order that crosses the book at arrival.
- Quote five shares per side with a ±25-share net cap. Keep quotes already active at the desired price. Apply 250 ms or 1,000 ms to cancel/replace decisions. Cancel in the final 10 seconds subject to the same delay. Carry remaining inventory through settlement. The replay assumes funded outcome inventory, a zero maker fee, and zero rebate or other incentive income. [Polymarket fee schedule](https://help.polymarket.com/en/articles/13364478-trading-fees)
- The main fill rule requires an aggressive Up-token print at a price strictly beyond the resting quote. A print can fill up to its own quantity at the simulated limit price. The touch sensitivity also credits prints at the quoted price with zero queue ahead. Neither estimates actual queue rank. The replay approximates the exchange and receipt views of the book on a 250 ms grid, uses immediate fill awareness, and models effective cancel/replace as one step. Fill estimates also omit executable prints on the complementary token. Quote size, queue competition, and dedicated connectivity can change the result.

| Baseline target width | Median live two-sided width | Shares filled | Settlement P&L | P&L per share |
| --- | ---: | ---: | ---: | ---: |
| 2¢ | 5¢ | 104,469 | −$2,957 | −2.83¢ |
| 4¢ | 6¢ | 94,482 | −$2,755 | −2.92¢ |
| 6¢ | 7¢ | 85,044 | −$2,474 | −2.91¢ |

These rows use 250 ms and strict trade-through fills. The archived book’s median two-sided spread was **1¢**. The live quote widths reflect outward rounding and the prices needed to keep orders passive.

## Did order flow help?

The VWAP rule moves the center 25% of the way from fair value toward the preceding five-second Up trade VWAP, capped at 3¢ and enabled with at least 50 shares traded. The signed-flow rule shifts the center up with aggressive buys and down with aggressive sells by up to 3¢, with the signed share imbalance divided by total traded shares plus 50. The combined rule adds both shifts with a 5¢ cap. The guard instead widens only the threatened quote by the magnitude of the flow signal. The midpoint control moves 25% of the way toward the live book midpoint, capped at 3¢.

| 4¢ target, 250 ms, strict fill | Shares filled | Settlement P&L | P&L per share | 5 s markout per share |
| --- | ---: | ---: | ---: | ---: |
| Chainlink fair value | 94,482 | −$2,755 | −2.92¢ | −2.85¢ |
| Add trade VWAP | 97,177 | −$2,836 | −2.92¢ | −2.83¢ |
| Add signed imbalance | 97,025 | −$2,618 | −2.70¢ | −2.81¢ |
| Add VWAP and signed imbalance | 99,928 | −$2,679 | −2.68¢ | −2.79¢ |
| Widen against signed flow | 86,647 | −$2,516 | −2.90¢ | −2.89¢ |
| Blend toward the book midpoint | 97,699 | −$2,845 | −2.91¢ | −2.84¢ |

A five-second markout values the fill at the subsequent market midpoint, in the direction of the order. For the baseline, the midpoint itself drifted **1.86¢ against the fill** on average, measured from immediately before the print to five seconds later. The guard traded 8.3% fewer shares and had essentially the same loss per share. The combined rule gained 0.24¢ per share versus the baseline, with mixed day-to-day changes. VWAP slightly improved the Brier score from 0.1718 to 0.1710, while the contemporaneous book midpoint scored 0.1674 on the same 2,882 forecast observations. Under the zero-queue touch sensitivity, all six variants still lost, including −0.71¢ per share for the baseline and −0.58¢ for the combined rule.

The aggressor side helped more as a quoting input than VWAP did on this sample. These observations cannot identify the cause of the flow. A BTC price move can reach another feed or other participants before it reaches the settlement-feed capture, and that repricing can look like toxic order flow. The archived raw Chainlink feed arrived a median 1.35 seconds after its observation timestamp. A follow-up can test whether the signed-flow signal adds information after a faster BTC spot or futures feed is included.

## Follow-up on prediction accuracy and execution losses

Classifying Up whenever the Gaussian fair value was at least 50¢, the model got **56.8%, 65.0%, 75.1%, 91.8%, and 98.7%** of the 1,110 settlements right at 5, 30, 120, 240, and 285 seconds into the round, respectively. On the identical 1,099 markets where both estimates were available at two minutes, the model picked 75.1% correctly and the book midpoint picked 75.5%. The late fair-value percentages include markets whose books were already one-sided or otherwise outside the midpoint filter. [Accuracy by checkpoint](diagnosis-accuracy.csv)

The fill attribution covers 93,084 of the original 94,482 filled shares. The model at order posting valued the trades **5.14¢ per share above their cost** in the direction of the trade. By the last sampled market midpoint before the print, those fills were already worth **0.99¢ less than their execution price**. The midpoint then moved another **1.86¢ against the fill** over five seconds, with another **0.06¢ loss** from the five-second mark to settlement. The components sum to a **2.90¢ loss** on the matched subset. This is a description of price changes around fills, and the archive does not identify whether the taker reacted to faster BTC data or local order flow. [Fill attribution](diagnosis-attribution.csv)

Matching offsetting fills in first-in, first-out order, round trips completed before expiry lost **$1,769.61**, or **64.2%** of the original 4¢ baseline loss. Residual inventory held to the binary payout lost **$985.67**, or **35.8%**. The strategy used passive fills for inventory reduction and canceled resting orders in the last ten seconds. It had zero stop-loss triggers and took no liquidity to flatten. The residual loss measures those fills from entry to payout. A forced exit would require pricing an executable trade while the contract was still open. [Inventory attribution by market](diagnosis-inventory.csv)

To isolate the quote center, a second replay let both strategies quote on the same decision seconds where the model and valid midpoint were available. At the 4¢ target and 250 ms delay, Chainlink-centered quotes lost **2.92¢ per share** and midpoint-centered quotes lost **2.96¢ per share**. The Chainlink settings continued to lose at 10¢ and 16¢ target widths and with a zero order delay. The zero-delay case keeps the one-second decision cadence and the historical feed delays. These are controlled changes to the tested strategy. [Pricing counterfactuals](diagnosis-pricing.csv)

## Order timing and improving the best quote

The baseline replay recalculated once a second and applied a 250 ms order delay. The archived Chainlink spot observations took a median **1.35 s** to reach the recorder, and the first scheduled simulated arrival using an observation was a median **2.25 s** after that observation. The archive printed distinct executed Up trades a median **93 ms** apart within the same market. The median age of a simulated filled order was **948 ms** after modeled arrival. The trade tape gives execution cadence. Live acknowledgment times and individual traders’ reaction speeds remain unmeasured. [Latency measurements](replay-latency.csv)

Only **6,814 of 256,751** eligible two-sided decision points left a valid price strictly inside the spread on our one-cent grid. Just **638 of 13,628** proposed price improvements were still strictly inside the historical exchange book at the simulated 250 ms arrival. Placement is subject to the market’s current tick size. [Opportunity counts](price-improvement-opportunities.csv) · [Polymarket order documentation](https://docs.polymarket.com/trading/place-orders)

Adding one-cent price improvements when available to the original 4¢ strategy left strict-fill P&L per share essentially unchanged, at **−2.91¢ versus −2.92¢**. A selective strategy that quoted only when it could improve the visible price and preserve a 1¢ cushion against the inventory-adjusted model lost **$27.34 on 3,185 shares** under strict trade-through fills. It gained **$53.43 on 5,283 shares** when all touched orders were assumed first in queue. The change in sign shows sensitivity to fill priority. Both are same-tape simulations with zero maker fee and zero rebate. [Price improvement comparison](price-improvement.csv)

## Faster feed and quote replay

I replayed the same 1,110 markets and kept the 4¢ target spread, inventory rules, contract targets, trade prints, fill pricing, and settlements. The BTC timing scenarios assign earlier receipt timestamps to the same one-second Chainlink spot observations. The official opening TWAP kept its recorded availability. The book timing scenarios independently use the actual captured book or make exchange updates visible 500 ms after the exchange timestamp. The order delay and decision cadence are separate controls. [Configurations and fills](latency-counterfactual.csv) · [Daily results](latency-counterfactual-daily.csv)

| BTC spot delay | Quote interval | Median BTC observation to first modeled order arrival | P&L per share |
| --- | ---: | ---: | ---: |
| Recorded, about 1.35 s median | 1,000 ms | 2,250 ms | −2.92¢ |
| 1,000 ms or 500 ms | 1,000 ms | 1,250 ms | −2.84¢ |
| Recorded | 250 ms | 1,750 ms | −2.47¢ |
| 1,000 ms | 250 ms | 1,250 ms | −2.40¢ |
| 500 ms | 250 ms | 750 ms | −2.33¢ |

These rows all use the captured prediction-market book, a 250 ms order delay, and strict trade-through fills. At one decision per second, the fixed 500 ms and 1,000 ms spot delays produce identical inputs because the observations themselves are timestamped on whole seconds. Faster spot plus faster decisions reduced losses on all four days and cut the aggregate loss from **$2,755.28 to $2,058.38**. Every strict-fill scenario remained negative. Under the touch model, the only positive cases assumed both a 250 ms quote interval and zero order delay. They also assumed first-in-line fills for touches. [Modeled reaction times](latency-counterfactual-clocks.csv)

The recorded prediction-market book itself was much faster than the spot observations. A sample of 2.47 million book updates had **5.1 ms median** event-to-capture delay and **10.0 ms** at the 90th percentile. Imposing 500 ms of book lag on the 500 ms spot and 250 ms quote case worsened strict-fill P&L from **−2.33¢ to −2.65¢ per share**. The collector’s timing is specific to its connection, and the synthetic timing experiment does not measure any competitor’s reaction speed. A direct exchange BTC feed is a plausible faster input, with its own price differences relative to the contract’s settlement benchmark. [Book capture timing](latency-book-capture.csv) · [PMData collection setup](https://github.com/mileswangs/polymarket-historical-data) · [Coinbase exchange data channels](https://docs.cdp.coinbase.com/exchange/websocket-feed/channels)

## VWAP-triggered quote checks

The event rule recalculated quotes early when the trailing five-second Up trade VWAP moved 0.5¢, 1¢, or 2¢ from its level at the previous check. It used at least 50 shares and required a new trade to arrive. The hybrid could also fire on a 1¢ move in model fair value. Timer fallbacks were one or two seconds, and a separate VWAP-only variant had no periodic fallback. Decisions use trade receipt time on a 50 ms grid with at most one cancel/replace cycle in flight at the modeled 250 ms order delay. The 4¢ spread formula, inventory management, settlement, and fill rules stayed the same. [Refresh-policy comparison](vwap-refresh.csv) · [Daily results](vwap-refresh-daily.csv)

| Quote check policy, recorded BTC feed | Checks per market | Order submissions attempted per market | Settlement P&L | P&L per share |
| --- | ---: | ---: | ---: | ---: |
| Fixed 250 ms | 1,160 | 272 | −$2,136 | −2.47¢ |
| Fixed 850 ms | 341 | 203 | −$2,507 | −2.69¢ |
| Fixed 1 second | 290 | 190 | −$2,755 | −2.92¢ |
| 1¢ VWAP move or 1-second fallback | 336 | 208 | −$2,614 | −2.70¢ |
| Fixed 1.2 seconds | 242 | 175 | −$2,755 | −2.85¢ |
| 1¢ VWAP or fair-value move, with 2-second fallback | 247 | 196 | −$2,718 | −2.67¢ |
| 1¢ VWAP move with no timer | 124 | 128 | −$2,888 | −2.76¢ |

The table uses strict trade-through fills. The one-second rule with VWAP improved on its slower timer and was roughly level per share with an 850 ms timer that did similar work. The hybrid also improved per-share P&L against the comparably active 1.2-second control, while steady 250 ms checks still produced the smallest total and per-share loss. The comparable timers were chosen by observed check counts after the first run. All 56 settings lost across both feed timings and both fill rules. VWAP affected the timing of the check. An order already resting at the same desired price kept its place in the replay.

## Volatility and the fills that drive the loss

The model already re-estimated volatility at each check from recent data and held the estimate fixed over the remaining horizon. In the faster setup with a 500 ms spot feed, 250 ms quote checks, and 250 ms order delay, replacing the 15-minute lookback with one minute moved strict-fill P&L from **−2.33¢ to −2.31¢ per share**. Brier score on the same 2,882 observations went from **0.1707 to 0.1759**. I also tested three minutes, a blend of one- and 15-minute variances, and scaling the default estimate by 0.5× to 2×. All volatility variants lost under trade-through fills. The most favorable strict result was roughly **−2.19¢ per share**. Half volatility produced a small **+$54** total under zero-queue touch fills, where fill priority is assumed. [Volatility sensitivity](volatility-sensitivity.csv) · [Matched probability scores](volatility-calibration.csv)

At matched decision times, using the actual book midpoint as the quote center still lost **2.50¢ per share**, versus **2.33¢** around the model center. Under strict fills, orders at the best price when they arrived lost **1.56¢ per filled share**. Orders behind the best price at arrival lost **3.47¢**. In the separate zero-queue touch run, fills with a print exactly at the quote made **0.38¢ per share**, while fills with a print past the quoted price lost **2.68¢**. These cohorts describe fills in the simulator. The archive has public trades and book size, while our hypothetical private queue rank and resulting at-price fill rate are unknown. [Fill cohorts](fast-replay-fill-cohorts.csv)

Across the 86,925 strict-fill shares with all attribution marks available, the prices looked **4.96¢ favorable** according to the model when posted. By the last sampled midpoint before the fill, they were **0.52¢ unfavorable**. The midpoint moved a further **1.94¢ against the fills** over the next five seconds. That gap is the strongest measured mechanism. Repricing more quickly and changing volatility both helped some configurations without eliminating the adverse fill mix. [Faster replay attribution](fast-replay-attribution.csv)

## A dynamic probability blend on held-out days

I fit a regularized logistic blend of the Chainlink fair-value log odds and the contemporaneous book-midpoint log odds using August 18 and 19 (535 markets). Separate coefficients apply at 0–60, 60–180, and 180–300 seconds elapsed. I froze them before evaluating August 20 and 21 (575 markets). The forecast comparison uses 13,307 shared snapshots, at ten-second intervals, where both forecasts were available. Each maker replay uses the same decision-time support, a synthetic 500 ms Chainlink spot feed, 250 ms quote checks, a 250 ms order delay, and a 4¢ target spread. [Frozen coefficients](online-pricing-parameters.csv)

| Probability used as the quote center | Brier score | Strict-fill P&L | Strict-fill P&L per share |
| --- | ---: | ---: | ---: |
| Chainlink model | 0.1787 | −$1,541 | −2.97¢ |
| Book midpoint | 0.1761 | −$1,498 | −2.76¢ |
| Equal probability blend | 0.1766 | −$1,571 | −2.95¢ |
| Fitted time-varying blend | 0.1774 | −$1,206 | −2.81¢ |

The fitted blend improved the forecast score and strict-fill P&L versus Chainlink alone. It filled **17% fewer shares** and had a smaller loss per share. The book midpoint had the best Brier score on this sample. With optimistic touch fills, the fitted blend lost **0.75¢ per share** versus **0.60¢** for Chainlink. The sample is short, and both fill models are simulated. The Python scalar inference took about **0.6 microseconds** per call from already available inputs. The figure excludes feed delivery, parsing, order signing and submission, and exchange acknowledgment. [Holdout results](online-pricing-holdout.csv) · [Inference timing](online-pricing-inference.csv)

## Cancel when the theoretical price moves

I compared scheduled repricing with recalculating the theoretical bid ceiling and ask floor every 50 ms on the same 1,110 markets. The protective rule sends a cancel on the single side that breaches its bound and keeps a safe order resting. The hybrid also moves safe quotes toward their updated targets on the 250 ms schedule. All variants use the same sequential order lifecycle. A cancel takes the modeled command delay to become effective, fills can happen in that interval, and a replacement is computed from the latest data after the cancel takes effect. Posting applies the command delay again and rejects orders that would take liquidity. The quote check grid and command delays are simulation inputs. [Protective quote replay](protective-quote-replay.csv) · [Daily breakdown](protective-quote-replay-daily.csv)

| Policy, 250 ms per command | Filled shares | P&L | P&L per share | Resting time outside theoretical bounds | At or ahead of historical best |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scheduled 250 ms | 75,424 | −$1,933 | −2.56¢ | 4.10% | 34.23% |
| Cancel unsafe only, check every 250 ms | 39,249 | −$1,185 | −3.02¢ | 1.05% | 5.86% |
| Cancel unsafe only, check every 50 ms | 40,137 | −$1,276 | −3.18¢ | 0.75% | 5.95% |
| Fast cancel plus scheduled repricing | 75,070 | −$1,924 | −2.56¢ | 3.01% | 34.01% |

These rows use Chainlink with recorded latency and strict trade-through fills. The time-at-best column only uses observations with a valid two-sided historical book. The 50 ms protective-only policy cut stale quote exposure by about **82%**, but quotes spent less time competitive, fill volume fell **47%**, and the loss per filled share increased. Of **1,478** shares filled outside this policy's model bounds, **1,467** filled after its risk cancel had already been sent and before it took effect. The hybrid cut stale quote exposure **27%** with roughly the same volume and P&L as the scheduled control.

At the hypothetical **100 ms per-command delay**, the hybrid improved strict-fill loss per share to **2.03¢**, from **2.27¢** for the scheduled control at that delay. It traded more shares and lost **$1,437**, versus **$1,392** for the scheduled control. The hybrid made **$91** under the optimistic first-in-queue touch assumption. All strict-fill cases lost. A separate comparison using the frozen probability blend on August 20–21 is in the same CSV. Those two days form the price blend's held-out sample. The scheduled control here uses sequential cancel and then post, while earlier sections used a single simulated cancel/replace delay.

### Closed trades versus inventory held to expiry

I matched offsetting fills first-in, first-out within each market and assigned the remaining lots to settlement. These results use the recorded Chainlink feed, 250 ms command delay, and strict trade-through fills. Each row reconciles to the corresponding replay. [Inventory breakdown](protective-quote-inventory.csv)

| Policy | P&L on lots closed by opposite fills | P&L on inventory held to settlement | Total P&L |
| --- | ---: | ---: | ---: |
| Scheduled 250 ms | −$1,343.58 | −$589.51 | −$1,933.09 |
| Cancel unsafe only, check every 50 ms | +$2,403.79 | −$3,680.05 | −$1,276.26 |
| Fast cancel plus scheduled repricing | −$1,349.15 | −$574.48 | −$1,923.63 |

For the hybrid, **70%** of the loss was already realized on lots closed by opposite fills. Over the fills with marks available, the original model implied **5.63¢ per share** of favorable pricing when orders were sent. Immediately before the fill, the market midpoint was **1.90¢ per share against us**, and it moved another **0.65¢ against us** over the next five seconds. Settlement and the five-second mark differed by **0.01¢ per share** on that matched set. Under the optimistic touch model, the hybrid’s closed trades lost **$1,172.56** and settlement inventory made **$536.88**. [Fill attribution](protective-quote-fill-attribution.csv)

The cancel-only strategy finished with **87%** of its residual shares on the losing side. The same residual lots for which both book marks were available had a **$592** loss at their five-second marks and a **$3,669** loss at settlement. Those marks are a hindsight accounting split of the actual residual lots. At the normal final cancellation deadline, only **15%** of the cancel-only residual share exposure was in markets with a displayed exit-side quote. The display supplies a price, while depth, fees, and order timing would govern an executable unwind. [Residual inventory marks](protective-quote-residual-markout.csv)

## Quote width at faster modeled order speeds

An independent benchmark reported Amsterdam medians of about **1.2 ms ICMP ping** and **6 ms time to first byte** for a read-only HTTPS request. PMData separately reports **4.6 ms median** from order-book event timestamp to WebSocket receipt in London. Cancel and post effectiveness is a separate timing input. This replay uses fixed **10, 50, 100, and 250 ms per simulated command** as sensitivity scenarios. [Amsterdam endpoint benchmark](https://dev.to/bluewhale-quant-lab/i-measured-polymarkets-api-latency-from-5-regions-heres-the-script-and-the-results-3mjm) · [PMData London capture methods](https://pmdata.dev/polymarket-order-book-data)

I kept the same 1,110 markets, recorded Chainlink feed, 50 ms protective checks, 250 ms scheduled repricing, position cap, and sequential cancel-then-post lifecycle. I changed only the width and order delay and used a 10 ms book replay grid so the faster setting could take effect between quote checks. A fresh order is also rejected if it would cross the strategy’s own opposite quote. The normal-width 250 ms strict-fill baseline exactly reproduced the earlier total and fill count. [All settings](width-latency-sweep.csv) · [Daily results](width-latency-daily.csv)

| Target width | Strict P&L at 250 ms | Strict P&L at 100 ms | Strict P&L at 50 ms | Strict P&L at 10 ms | Strict P&L per share at 10 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tighter, 2¢ | −$2,060 | −$1,612 | −$1,376 | −$1,267 | −1.70¢ |
| Normal, 4¢ | −$1,924 | −$1,437 | −$1,250 | −$1,207 | −1.73¢ |
| Wider, 8¢ | −$1,629 | −$1,248 | −$1,054 | −$995 | −1.69¢ |

At 10 ms the median live two-sided widths were **6¢, 7¢, and 9¢** in the stricter replay, respectively. The wider variant traded about **21% fewer shares** than the tighter variant for an almost identical loss per share. Most of the normal quote's improvement came before the final step from 50 to 10 ms, which saved **$43**. Across the three widths no strict 10 ms run made money on any of the four days. The zero-queue touch sensitivity made **$382**, **$315**, and **$229** respectively at 10 ms. All three touch variants made money on the first two days and lost money on the last two. The sensitivity depends on reaching and filling at a touched quote before orders already queued there.

## VWAP-weighted midpoint at low latency

I tested a quote center of **50% current Polymarket midpoint plus 50% five-second trade VWAP**, with a 50-share floor for using VWAP and a midpoint fallback. Trade VWAP uses only Up prints already received by the simulated strategy. The current Chainlink model, raw midpoint, and VWAP blend all use the same eligible decision times with valid book and Chainlink readings. The blend’s values come from the book and trades. Inventory skew, position limits, sequential cancel and replacement, and settlement logic are shared across the three centers. [Quoting results](vwap-mid-quoting.csv) · [Daily results](vwap-mid-quoting-daily.csv)

| VWAP blend target width | Median live spread, strict fills | P&L with strict fills | P&L per share | P&L with zero-queue touch fills |
| --- | ---: | ---: | ---: | ---: |
| 2¢ | 4¢ | +$594 | +0.78¢ | +$2,514 |
| 4¢ | 5¢ | +$515 | +0.87¢ | +$1,828 |
| 8¢ | 9¢ | +$493 | +1.45¢ | +$1,170 |

These rows assume **10 ms per command, 10 ms protective checks, and scheduled repricing every 50 ms**, on all 1,110 markets. At the 4¢ target the blend earned money on three of the four days under strict fills. At the preceding **50 ms protective and 250 ms scheduled cadence**, it lost **$236** with the same 10 ms command delay. With the faster cadence, shifting command delay to **30 ms and 50 ms** reduced the strict result to **+$262 and +$35**. Requiring the order to rest for **50 ms or 100 ms** before allowing a simulated fill yielded **+$218 and +$50** at the original 10 ms command delay. The resting-age checks stress the timing of fills, and actual queue position stays unknown.

Under the faster cadence and the normal 4¢ target, the raw book midpoint did better than the blend and earned **$1,283 (+2.50¢ per share)** with strict fills. The Chainlink control lost **$92**. All figures are historical replay results. P&L uses zero maker fees and zero rebates, and the historical market does not react to our hypothetical orders.

## Where added order latency erases the edge

I reran the VWAP blend and the raw midpoint with the **4¢ target**, **10 ms protective checks**, and **50 ms scheduled repricing** on the same 1,110 markets. Market data and the quote rule stayed fixed. The delay applied separately to each cancel and post. I used 10 ms increments from 10 to 100 ms, followed by 120, 150, 180, 200, and 250 ms. [Latency curve](vwap-mid-latency-curve.png) · [Full sweep](vwap-mid-latency-sweep.csv) · [Daily results](vwap-mid-latency-sweep-daily.csv)

| Delay per command | VWAP + midpoint P&L | VWAP + midpoint 5 s markout | Midpoint-only P&L | Midpoint-only 5 s markout |
| --- | ---: | ---: | ---: | ---: |
| 10 ms | +$515 | +0.76¢ | +$1,283 | +2.39¢ |
| 30 ms | +$262 | +0.43¢ | +$679 | +1.94¢ |
| 40 ms | +$171 | +0.07¢ | +$485 | +1.33¢ |
| 50 ms | +$35 | −0.15¢ | +$368 | +0.95¢ |
| 60 ms | −$29 | −0.18¢ | +$147 | +0.28¢ |
| 70 ms | −$222 | −0.54¢ | +$8 | −0.04¢ |
| 80 ms | −$329 | −0.93¢ | −$109 | −0.44¢ |
| 100 ms | −$459 | −1.35¢ | −$184 | −1.05¢ |
| 120 ms | −$576 | −1.79¢ | −$476 | −1.61¢ |

The table uses strict trade-through fills. The blend's markout was nearly zero at 40 ms, first negative at **50 ms**, and aggregate P&L first negative at **60 ms**. The midpoint control held up about 20 ms longer on each measure. Using 5,000 resamples of 16 six-hour blocks, the blend's 90% range for the five-second markout first included zero at 40 ms and was entirely negative at 70 ms. For the midpoint, the corresponding points were 60 and 90 ms. Aggregate P&L ranges included zero much earlier, including **−$7 to +$1,039** for the blend at 10 ms. By 120 ms both P&L ranges were entirely negative. These describe variation within the four archived days.

In the optimistic touch sensitivity, aggregate P&L remained positive longer. Its first negative point was 90 ms for the midpoint and 180 ms for the blend. Those later crossovers depend on receiving fills at the quoted price ahead of the existing queue.

## Separating the price signal from the timing

I held the order strategy fixed at a 4¢ target, 10 ms protective checks, 50 ms scheduled requoting, and 10 ms per cancel or post. Every pricing variant used the same decision-time support, retaining **99.7%** of the original live-model checks across all 1,110 markets. The instantaneous Chainlink counterfactual makes the same one-second spot observations available at their observation timestamps and keeps the official opening reference’s recorded receipt time. The matched-clock midpoint instead reads the archived book at each BTC observation timestamp and reveals that old snapshot when the corresponding BTC report actually arrived. [Full comparison](price-vs-latency.csv) · [Daily results](price-vs-latency-daily.csv)

| Pricing input | Strict-fill P&L | P&L per filled share |
| --- | ---: | ---: |
| Chainlink, recorded arrivals | −$125 | −0.20¢ |
| Chainlink, 500 ms spot delivery | −$26 | −0.04¢ |
| Chainlink, spot values delivered immediately | +$95 | +0.16¢ |
| Live midpoint | +$1,250 | +2.47¢ |
| Live midpoint plus trade VWAP, equal weights | +$467 | +0.80¢ |
| Midpoint sampled at BTC observation times, immediately available | −$207 | −0.33¢ |
| Midpoint sampled and delivered on the recorded BTC clock | −$128 | −0.20¢ |
| Full-cadence midpoint delayed by 1,350 ms | −$222 | −0.35¢ |

The original Chainlink center differed from the contemporaneous midpoint by **3.49¢ at the median** and **10.84¢ at the 90th percentile**. Zero spot delivery delay narrowed those gaps to **3.04¢ and 9.11¢**. The midpoint sampled at the BTC observation times had a **0¢ median** difference and **2¢ at the 90th percentile**, while still losing under the strict fill rule. With the same live order handling, moving the quote center partway to recorded Chainlink reduced the live midpoint’s **+2.47¢ per share** to **+1.70¢** at 25% Chainlink weight and **+0.70¢** at 50% weight. [Price-gap distribution](price-vs-latency-gaps.csv)

On matched probability checkpoints, the live midpoint’s Brier score was **0.1661** and the instantaneous Chainlink model scored **0.1674**. The two forecasts were closer on that score than on simulated fill P&L. For the recorded Chainlink model, strict fills looked **8.36¢ favorable** according to the model at order request and were **0.05¢ underwater** against the last sampled midpoint before execution. Live-midpoint fills still had **2.46¢** of headroom against that pre-fill midpoint. This separates forecast accuracy from the price of executed quotes. The counterfactual changes the timing of existing observations, so the results do not establish how an independent, faster BTC feed would perform.

### Forecast quality when the model disagrees with the market

The **3.49¢** median absolute gap compares two probability estimates for a $1 payout, equivalent to 3.49 percentage points. The mean absolute gap was **5.01¢** on the separately scored ten-second checkpoints. These gaps describe disagreement with the book midpoint. Settlements supply the outcome labels for comparing forecast quality. [Disagreement results](price-forecast-disagreements.csv)

Across 25,773 matched checkpoints from the 1,110 markets, the recorded Chainlink-driven model scored **0.1695 Brier** and the midpoint scored **0.1661**, with lower scores preferred. The midpoint remained better when the forecasts differed by at least 5¢ (**0.1778 versus 0.1867**) and by at least 10¢ (**0.1806 versus 0.2030**). In the 4,535 checkpoints where our model was at least 5¢ above the market, it forecast **56.9% Up** on average, the midpoint averaged **46.9%**, and **48.0%** ultimately settled Up. These are repeated observations within rounds. The CSV includes paired 90% resampling ranges using six-hour blocks within the four archived days. The instantaneous spot counterfactual reduced the all-checkpoint Brier gap, and a direct, faster exchange feed remains a distinct input to evaluate.

## A weighted slope as a quote signal

I fit a line to the last **five seconds of the Up bid/ask midpoint**, sampled every **100 ms**. The recency weight has a **1.5-second half-life**. The volume weight is the square root of one plus received Up trade volume per 100 ms divided by 25, capped at 200 shares before transforming. I evaluated the slope with the ordinary weighted regression 95% and 99% cutoffs, and with a separate noise screen scaled by trailing one-second price changes. The quote shift was one quarter-second of the fitted slope, capped at 1¢. The protection variant widened only the vulnerable side. All policies used the same 4¢ target, quote management, inventory rule, and observed book. [Forecast results](slope-forecast.csv) · [Quote results](slope-quoting.csv)

The nominal 95% and 99% slope screens fired on **78.5%** and **73.8%** of the one-second forecast checkpoints. The slope’s sign was correct on **49.2%** and **49.1%** of the subsequent non-flat one-second moves. The mean signed one-second moves were **−0.033¢** and **−0.037¢**. The price-change noise screen fired on **6.3%** of checkpoints and also showed reversal, averaging **−0.221¢** over the subsequent second. The series have overlapping observations, so these are measured continuation rates rather than binomial significance tests. In a separate check using 10,000 simulated zero-drift random walks of 51 observations, the same price-level regression declared a slope at the nominal 95% and 99% cutoffs **81.4%** and **75.6%** of the time. Adjacent price levels share past shocks, which invalidates interpreting the ordinary intervals as strong evidence of future direction. [Phillips on regressions of persistent price levels](https://elischolar.library.yale.edu/cowles-discussion-paper-series/997/)

| 10 ms per command, strict fills | Filled shares | P&L | P&L per share |
| --- | ---: | ---: | ---: |
| Raw midpoint | 51,254 | +$1,283 | +2.50¢ |
| Shift both quotes, nominal 95% screen | 51,958 | +$1,221 | +2.35¢ |
| Shift both quotes, nominal 99% screen | 51,930 | +$1,217 | +2.34¢ |
| Widen exposed side only, nominal 95% screen | 46,816 | +$1,261 | +2.69¢ |

Shifting both quotes failed to improve total P&L at either 10 or 30 ms under either fill assumption. The 95% one-sided protection improved P&L per filled share under the 10 ms trade-through assumption while lowering volume and total P&L. It added about $9 in the 30 ms strict replay and lost ground to the midpoint baseline under the touch assumption at both delays. [Daily quote results](slope-quoting-daily.csv)

## Testing changes instead of levels

I tested whether the **mean signed midpoint change** was different from zero using the last 50 nonoverlapping 100 ms changes. I also tested ten nonoverlapping 500 ms changes, and a 100 ms version with exponential recency weights, recent trade-volume weights, and a standard-error adjustment for correlation through five lags. For the quote replay, a signal moved the center by a quarter-second of its estimated drift, capped at 1¢, or widened just the exposed side. The market sample, 4¢ target, and midpoint baseline matched the slope study. [Price-change forecasts](price-change-forecast.csv) · [Quote comparisons](price-change-quoting.csv)

Testing changes fixed the worst failure of the simple levels test in the zero-drift random-walk check. The nominal 95% test on 100 ms changes triggered **5.16%** of the time versus **81.39%** for the levels test. In the real book the direct change test triggered on **9.3%** of one-second forecast checkpoints. It picked **56.5%** of the next non-flat 250 ms moves and **51.3%** of the next non-flat one-second moves. The weighted test picked **60.8%** over 250 ms, for an average signed gain of **0.12¢** per signal including flat outcomes. At one second that shrank to **0.03¢**, with a six-hour block resampling range that crosses zero. The short-lived predictability is smaller than the replay’s 1¢ quote grid. [Forward results by horizon](price-change-forecast.csv) · [Newey–West standard errors](https://www.nber.org/system/files/working_papers/t0055/t0055.pdf)

At 10 ms with strict fills, the plain midpoint made **$1,283.33**. Shifting both quotes with the unweighted 95% price-change signal made **$1,283.23**. The weighted variant made **$1,324.24**, with about **$41** more total from a larger fill volume and virtually unchanged **2.50¢ per share**. At 30 ms its improvement was **$2.96** under strict fills, and it lost **$30.01** relative to the midpoint under optimistic touch fills. The reversal variant gained **$43.68** at 10 ms under strict fills, with the gain concentrated in the first two days. The test showed a little very short-horizon directional information, and the quoted edge was sensitive to fill assumptions and latency. [Daily quote comparisons](price-change-quoting-daily.csv)

## Reproduce

```sh
python -m pip install 'numpy>=1.24,<2.1' 'scipy>=1.10,<1.15' 'polars==1.32.3' 'numba==0.60.0'
python backtest_btc5m.py --cache /path/to/btc5m-cache
python diagnose_btc5m.py --cache /path/to/btc5m-cache
python backtest_btc5m_improvement.py --cache /path/to/btc5m-cache
python backtest_btc5m_latency.py --cache /path/to/btc5m-cache
python backtest_btc5m_refresh.py --cache /path/to/btc5m-cache
python diagnose_btc5m_volatility.py --cache /path/to/btc5m-cache
python backtest_btc5m_online_pricing.py --cache /path/to/btc5m-cache
python backtest_btc5m_protective_quotes.py --cache /path/to/btc5m-cache
python diagnose_btc5m_protective_pnl.py --cache /path/to/btc5m-cache
python backtest_btc5m_width_latency.py --cache /path/to/btc5m-cache
python backtest_btc5m_vwap_mid.py --cache /path/to/btc5m-cache
python backtest_btc5m_vwap_mid.py --latency-sweep --cache /path/to/btc5m-cache
python diagnose_btc5m_price_vs_latency.py --cache /path/to/btc5m-cache
python diagnose_btc5m_price_vs_latency.py --forecast-gaps --cache /path/to/btc5m-cache
python backtest_btc5m_slope.py --cache /path/to/btc5m-cache
python backtest_btc5m_slope.py --price-changes --cache /path/to/btc5m-cache
```

The script fetches a pinned archive revision and writes [configuration totals](summary.csv), [daily results](daily.csv), and the underlying market, forecast, and spread results. The four days use about 1.6 GB of source data. The window is short, and the widths and flow coefficients are a sensitivity grid with no separate validation sample.
