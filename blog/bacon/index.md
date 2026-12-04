# Don't Average Your AI Judges — Calibrate Them

*A few hundred human labels can anchor a panel of AI judges to what people actually think. In BACON, the judges never decide the answer. They make the error bars smaller.*

**Lei Shi, Anlan Zhang, Rita Lyu, Zhengmian Hu, Tong Yu, David Arbour, Avi Feller, Ritwik Sinha**

---

![Hero figure: sampling distributions of three estimators of a pool-average score](figures/hero.png)

*__Figure 1. A cheap, consistent wrong answer versus an unbiased answer with tight error bars.__ This is an illustration on synthetic data. We build a pool of 4,000 items with known human scores and three simulated AI judges, each with its own offset and its own item-dependent bias. The blue line is the average of the judges' scores, and it comes out the same every time. Each histogram shows the estimates from 3,000 independent labeling rounds of 200 human labels. Averaging those 200 labels (gray) is centered on the truth but spread out. BACON uses the same 200 labels together with the judges (orange). It is also centered on the truth, and its standard deviation is about 40% smaller (0.043 vs. 0.070).*

Suppose you have 4,654 essays written by tenth graders and you want to know their average quality on a 1–6 rubric. Hiring trained raters to score all of them would cost thousands of dollars. Eight large language models can score every essay for about twenty dollars. The obvious move is to average the LLM scores and report that number.

The trouble is that the LLM average answers a different question: *what do these LLMs think of these essays?* Sometimes the answer is close to what a human rater would say, and sometimes it is far off. The LLM scores alone can't tell you which case you're in. More essays won't help either. If a judge is biased, scoring ten times as many essays just produces the same biased number with more confidence.

In this article we treat AI judges the way a survey statistician treats a cheap, imperfect instrument. Their scores are **auxiliary measurements**. They are useful because they correlate with the thing we care about, but they never define it. A small, randomly chosen set of human labels sets the *level* of the answer, and the judges, combined with what the item itself looks like, make it *precise*. We call the resulting protocol **BACON** (Budgeted humAn Calibration fOr modeling and evaluation with multiple AI judges). Below we explain why it works, then test it on essays, machine translations, and website screenshots.

---

## 1. Judges disagree with humans, and with each other

We start by looking at the raw judges. Across three tasks we collected scores from panels of off-the-shelf models and compared them with existing human labels:

- **PERSUADE (essays).** About 4,650 grade-10 argumentative essays with holistic human scores from 1 to 6 [1], scored by eight LLMs.
- **MQM (machine translation).** 14,180 English→German segments from ten translation systems, three of them human translators. Expert raters annotated each translation error by type and severity, and each segment's error score is non-negative (lower is better) [2]. Six LLMs produced the same kind of annotation.
- **WebDesign (screenshots).** University websites rated by people on six perceptual scales: aesthetics, trustworthiness, typicality, exemplar goodness, family resemblance, and usability [3]. Six vision-language models scored the same screenshots.

![Human vs. LLM score distributions on PERSUADE](figures/paper_persuade_judge_distributions.png)

*__Figure 2. Eight LLM graders and the human raters spread their scores very differently.__ Each line shows the share of grade-10 PERSUADE essays assigned each score from 1 to 6. Human scores (solid blue line; colors in this figure are its own) are spread out. Most LLMs pile up at 3. Llama-3.1-8B puts roughly three quarters of the essays at 4, a score humans give to about a quarter of them. Reproduced from our study's analysis code.*

The disagreement goes beyond PERSUADE. On MQM, some judges flag far fewer errors than human experts and others flag far more, and the plain average of all six judges predicts individual segments *worse than a constant* would (item-level $R^2 < 0$). On WebDesign, the VLMs answer on a different scale from the human ratings, so the raw judge average has $R^2 = -9.7$ against the human scores, even though its rank correlation is a respectable 0.56.

PERSUADE adds a subtlety. The *average* of all eight judges lands only about 0.03 points below the human corpus mean, because the individual biases happen to roughly cancel. That sounds like good news, but it is luck, and you can't check it without human labels. Nothing in the judges' scores tells you whether their mistakes will cancel on your data, and they don't on MQM or WebDesign.

**Bottom line:** raw judge scores are measurements of the judges. Using them as human scores is an untested assumption about how the two relate.

## 2. Why not just label everything?

If human labels are the gold standard, why not collect more of them? Mostly because of cost, and because human labels cover only the items you pay for.

![Cost comparison on a log scale](figures/cost.png)

*__Figure 3. Running a full panel of judges costs less than labeling a tenth of the essays once.__ These are illustrative costs for scoring all PERSUADE grade-10 essays. The judge and embedding token counts come from our run logs (22.2M input tokens and 37K output tokens for the eight-judge panel), priced at public API list rates. Human costs assume 2–4 minutes per essay at \$15/hour plus a 20% crowdsourcing platform fee.*

An eight-judge pass over every essay costs \$16–\$21, about 0.4 cents per essay. One human rating for just 10% of the essays costs \$279–\$559. So the real comparison is between human *coverage* and judge coverage, not between human *quality* and judge quality. The question we care about is: given a fixed human budget, can full-coverage AI signals make that budget go further than human labels alone, without inheriting the judges' biases?

## 3. Humans set the level, judges set the precision

The core estimator is old and simple. Survey statisticians call it a regression or difference estimator [4, 5], and the machine learning literature recently rediscovered it as prediction-powered inference [6]. Our contribution is not a new mean estimator. It is a protocol for feeding many biased judges into this estimator, plus an empirical study of what makes that work. The idea is still worth explaining, because it's what makes everything else safe.

Let $Y_i$ be the human score for item $i$, and let $X_i$ collect everything we can compute cheaply for *every* item: each judge's score, measures of how unsure the judges are, and an embedding of the item. We fit an **outcome model** $\hat f(X)$ that predicts the human score from these features. Then we pick $n$ of the $N$ items uniformly at random, get human labels for them, and estimate the population mean $\theta$ as

$$
\hat\theta \;=\; \underbrace{{\color{#D9480F}\frac{1}{N}\sum_{i=1}^{N} \hat f(X_i)}}_{\text{① average prediction over all } N \text{ items}} \;+\; \underbrace{{\color{#6B7280}\frac{1}{n}\sum_{i \in \mathcal S}\big(Y_i - \hat f(X_i)\big)}}_{\text{② average error on the } n \text{ human-labeled items}}.
$$

Term ① is the "just trust the model" answer. It covers every item cheaply, but it carries whatever bias $\hat f$ has. Term ② is that bias, measured directly. Because the labeled items $\mathcal S$ are a uniform random sample, the average error on them is an unbiased estimate of the average error over the whole pool. Subtracting it cancels the bias *in expectation, no matter how bad $\hat f$ is*.

![Anatomy of the estimator](figures/anatomy.png)

*__Figure 4. The labeled items measure the model's bias, and the estimator subtracts it.__ This is an illustration on synthetic data with a deliberately miscalibrated model. Left: the model's average prediction (3.52, dashed orange) is well above the true mean (3.12, black). Right: on 16 randomly chosen human-labeled items, the gray segments show the gaps between the human label and the prediction. Their average (−0.49) is the correction, giving 3.03. A single draw of 16 labels is noisy, and averaged over random draws the estimate centers on the truth.*

**So what do the judges buy?** If the bias correction makes any model unbiased, why spend effort on a good one? The answer is **variance**. When $n \ll N$, the uncertainty in $\hat\theta$ comes mostly from term ②, which averages $n$ noisy residuals:

$$
\operatorname{Var}(\hat\theta) \;\approx\; \frac{\operatorname{Var}\!\big(Y - \hat f(X)\big)}{n} \;+\; \frac{\operatorname{Var}\!\big(\hat f(X)\big)}{N}.
$$

A sample mean of human labels alone has variance $\operatorname{Var}(Y)/n$. If the model explains a fraction $R^2$ of the variation in human scores, the residual variance is roughly $(1-R^2)\operatorname{Var}(Y)$. So BACON behaves roughly like a sample mean computed from

$$
n_{\text{effective}} \;\approx\; \frac{n}{1 - R^2}
$$

human labels. An outcome model with $R^2 = 0.7$ makes 300 labels act like about 1,000. This is a rule of thumb that ignores the noise from fitting $\hat f$, but it gives the right intuition: **the judges' only job is to drive $R^2$ up.** If they're useless, $R^2 \approx 0$ and you get back the plain human-sample mean. You pay nothing in bias for a bad model. You just don't gain anything.[^orth]

**One trap: overfitting the residuals.** Term ② has to measure *genuine* prediction error. If $\hat f$ was trained on the same labeled items, a flexible model can memorize them, produce residuals near zero, and shrink both the correction and the confidence interval for no good reason. We use **cross-fitting** [7]. We split the labeled set into $K$ folds and compute each item's residual with a model trained on the other folds, so no item ever grades its own homework.[^folds] A model fit on all labeled items supplies the predictions in term ①.

**Confidence intervals come for free.** Under uniform (or any known, positive) sampling probabilities, $\hat\theta$ is consistent and asymptotically normal, and a standard sandwich variance gives valid intervals. The key conditions are that every item has a positive chance of being labeled and that labeling depends only on observed features. Uniform random sampling satisfies both by design.[^theory] For the mean, the computation fits in a few lines:

```python
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

def aee_mean(X, y_lab, lab_idx, k=5, seed=0):
    """Pool mean of the human score with a 95% CI.
    X: features for all N items (judge scores, uncertainty, embedding PCs).
    y_lab: human labels for the uniformly sampled items lab_idx."""
    N, n, X_lab = len(X), len(lab_idx), X[lab_idx]
    model = lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))
    f_all = model().fit(X_lab, y_lab).predict(X)              # term ①
    resid = np.empty(n)                                        # term ②, cross-fitted
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X_lab):
        resid[te] = y_lab[te] - model().fit(X_lab[tr], y_lab[tr]).predict(X_lab[te])
    theta = f_all.mean() + resid.mean()
    se = np.sqrt(f_all.var(ddof=1) / N + resid.var(ddof=1) / n)
    return theta, (theta - 1.96 * se, theta + 1.96 * se)
```

On the synthetic pool behind Figure 1 (200 labels, 400 repetitions), this interval covered the true mean 94% of the time, against a nominal 95%. The same estimating-equation machinery extends beyond the mean to quantiles and other summaries. We come back to this in Section 10.

**Bottom line:** human labels make the estimate *correct*, and the judges make it *precise*. The rest of the article is about the second half: how to build an outcome model with high $R^2$ from biased judges, and what can still go wrong.

## 4. The outcome model is a meta-judge, and it should see the item too

Rather than averaging the judges or taking a vote, we *learn* how to combine them. The outcome model takes three kinds of input for each item:

- **Judge scores** $\ell_i$, one per judge. A learned combination can down-weight a judge that is consistently off or simply noisy.
- **Uncertainty summaries** $u_i$, such as the average entropy of a judge's output tokens (when log-probabilities are available) or the spread of scores across repeated runs.
- **Item embeddings** $e_i$: text embeddings for essays and translations (`text-embedding-3-large`) and SigLIP image embeddings for screenshots [8], reduced to 64 principal components. They capture what the item is about and what it looks like: topic, style, layout. Those properties can predict human scores, and they can also predict *where* a particular judge goes wrong.

The model's form follows the type of score. We use proportional-odds (ordinal) regression for the 1–6 essay scores and ridge regression for the continuous WebDesign ratings. For MQM, about 13% of segments have no errors at all, so we use a hurdle model: one part predicts whether a segment has any errors, and a second part predicts how many it has if so.[^hurdle]

How much does each kind of input contribute? Figure 5 compares feature sets under the same five-fold held-out protocol.

![Held-out R² by feature family on three datasets](figures/features.png)

*__Figure 5. The best outcome model sees both the judges and the item, and which one matters more depends on the task.__ Each bar shows held-out $R^2$ for predicting human scores from one feature family (higher is better; WebDesign averages its six outcomes). Purple bars use only judge information, the green bar uses only item embeddings, and orange bars combine the two. The blue annotations are uncalibrated raw judge averages.*

Three patterns stand out.

**Calibration alone is a big step up from raw scores.** On PERSUADE, the eight judges' raw average reaches $R^2 = 0.36$. A calibrated model that sees nothing but the embeddings reaches 0.67, and the full model reaches 0.70. On WebDesign, calibration turns $R^2 = -9.7$ into 0.56.

**The item can matter more than the judges.** On PERSUADE, embeddings alone beat every judges-only model by a wide margin (0.67 vs. 0.40). We found this surprising. The essay's own text carries more usable information about its human grade than eight LLMs' 1–6 verdicts do. One possibility is that a single-digit score throws away most of what an LLM "noticed," while a rich embedding keeps it. MQM is the opposite: embeddings alone reach only 0.17, while judges carry most of the signal. In both cases the combination does best.

**Uncertainty features are optional.** Adding judge uncertainty consistently helps a judges-only model (PERSUADE 0.387→0.396, MQM 0.318→0.329, WebDesign 0.394→0.413) and slightly helps the full MQM model (0.387→0.393). Once embeddings are in the model, though, the gain on PERSUADE and WebDesign disappears (0.700→0.699 and 0.561→0.562). We treat this as useful negative evidence: uncertainty summaries are worth trying, but they aren't a required part of the recipe.[^pca]

## 5. Experiment 1: Does a better model buy tighter estimates?

The variance argument in Section 3 predicts that higher-$R^2$ outcome models should give smaller errors for the population mean, while every calibrated variant stays unbiased. To test this, we simulate repeated labeling rounds on the real data. In each of 200 rounds per budget, we label a uniform random fraction $\eta$ of the PERSUADE grade-10 essays (5% to 30%), fit each outcome model with cross-fitting, and compare its estimate of the mean with the true mean of all human scores.

![PERSUADE estimator bias, SD, and RMSE vs. budget](figures/paper_persuade_estimator.png)

*__Figure 6. Better outcome models give smaller errors, with one instructive failure.__ PERSUADE grade-10 essays, 200 repetitions per budget. Panels show bias, standard deviation, and RMSE of the estimated mean (lower is better). Colors in this figure are its own: gray is the human-only sample mean, blue is the full model (scores + uncertainty + embeddings), orange is judges only, and green is embeddings only. The purple dashed line marks the bias of the raw eight-judge average. Reproduced from our study's analysis code.*

How to read it: in the left panel, a curve hugging zero means an unbiased estimator. In the middle and right panels, a lower curve means a more precise one.

- **Every calibrated model is approximately unbiased** once the budget is reasonable, as the theory says.
- **The full model gives the most precise estimates** at most budgets. At $\eta = 30\%$ its standard deviation is about 0.015, against about 0.025 for the human-only sample mean. The ratio, about 0.6, is close to what the $\sqrt{1-R^2}$ rule of thumb predicts for an outcome model with $R^2 \approx 0.65$–$0.7$. In budget terms, the full model at 15% is about as precise as the sample mean at 25%.
- **At the smallest budget the gains are smaller, and one model fails.** At $\eta = 5\%$ (about 230 essays), the embeddings-only model, which has 64 features and an ordinal link, is *worse* than the plain sample mean: its bias is about −0.03 and its standard deviation is about 0.095, against 0.069. With so few labels, the model fit itself is noisy, and this noise isn't captured by the "average" $R^2$ of a model trained on more data. The full model's advantage at 5% is also modest (0.062 vs. 0.069). Bias correction protects you from a bad model's *bias*, but not from the extra variance a badly overfit model can add when labels are scarce. In practice, regularize hard and keep the model small when $n$ is in the low hundreds.

On **MQM**, the same experiment pools ten translation systems and estimates each system's mean error score. Every model stays within 0.02 of the true mean at every budget. The hurdle models reduce the standard deviation by roughly 10–17% relative to the human-only sample mean (for example, about 0.073 vs. 0.088 at $\eta = 30\%$). That gain is real but modest, and it matches the modest $R^2$ (≈0.39) available on this task. The 95% confidence intervals, Bonferroni-corrected across the ten systems, cover the truth at or above the nominal rate throughout.

A common reason to evaluate translation systems is to **rank** them. Figure 7 compares the system ranking implied by each method's estimates with the true human ranking.

![MQM system ranking quality vs. budget](figures/paper_mqm_system_ranking.png)

*__Figure 7. Calibrated judges improve system rankings modestly at every budget.__ Agreement between the ranking of ten MT systems estimated from budgeted labels and the ranking from all human labels (Spearman ρ and Kendall τ, higher is better; mean absolute rank error, lower is better). 200 repetitions. Gray is the human-only sample mean. Blue and orange are the hurdle models with and without embeddings, and green is embeddings only. Reproduced from our study's analysis code.*

The judges-based hurdle models rank systems more accurately than human labels alone at every budget, for example a mean rank error of about 0.36 vs. 0.42 at 30%. The embeddings-only model is no better than the plain sample mean, which is consistent with MQM's weak embedding signal in Figure 5.

**Bottom line:** the precision gain tracks the outcome model's $R^2$. It is substantial on PERSUADE, modest on MQM, and can disappear when the model is too complex for the label budget.

## 6. Experiment 2: How many judges, and which ones?

If judges exist to raise $R^2$, how many do you need? We measured the **panel frontier**: the held-out $R^2$ of the full model averaged over all sampled panels of each size, compared with a model that uses only embeddings (zero judges).

![R² vs. number of judges](figures/panel_size.png)

*__Figure 8. How much judges help depends on how much the item itself already reveals.__ Held-out $R^2$ of the full model as judges are added (orange; each point averages all sampled panels of that size), compared with an embeddings-only model (dashed green). Note the very different y-axis ranges.*

On PERSUADE, the embeddings already explain most of what can be explained, so the whole panel adds just 0.026 in $R^2$, with diminishing returns after the first one or two judges. On MQM, where embeddings are weak, judges add 0.22 and are still adding at six. WebDesign falls in between. **There is no universal number of judges.** Before paying for a full panel, measure this curve on a labeled pilot and stop where it flattens.

**One strong judge or many cheap ones?** Next we ran paired, cost-matched comparisons. In each repetition both arms see the *same* human labels, embeddings, and estimator, and differ only in which judges supply scores. On PERSUADE and MQM the two arms cost the same to within 1%. On WebDesign we deliberately made the panel cheaper.

![RMSE ratio of panel vs. single strong judge](figures/cost_matched.png)

*__Figure 9. A panel of cheaper judges is competitive with one strong judge at the same or lower cost.__ Each point is the ratio of the panel's RMSE to GPT-4.1's RMSE for the estimated population mean (100 paired repetitions per point). Points below 1 mean the panel did better. PERSUADE and MQM are matched within 1% on API cost. On WebDesign, the panel costs 48% as much, and there is one dot per perceptual outcome.*

The panel wins 2 of 4 budgets on PERSUADE, 3 of 4 on MQM, and 21 of 24 outcome-by-budget cells on WebDesign at half the price. The differences are mostly within ±5%, so the fair summary is *competitive or better*, not *dominant*. Confidence-interval coverage was 0.91–1.00 in both arms throughout. Because calibration absorbs each judge's quirks, a diverse panel of cheap models is a sensible default, especially when it costs less.

## 7. Experiment 3: What if the humans disagree?

Everything above treats the human labels as the anchor. But human labels are noisy too. Annotators disagree, and even curated benchmarks contain label errors [9]. In our MQM data, every segment was scored by three expert raters, and they disagree on 69–88% of segments, depending on the system. Does a noisy anchor break BACON?

We corrupt only the *calibration* labels and score the estimate against the *clean* population mean. On PERSUADE we shift 5–30% of sampled labels by ±1 point. On WebDesign we add Gaussian noise. On MQM we don't simulate anything: we use $k = 1, 2,$ or $3$ real raters per item while holding the *total* number of human ratings fixed, so labeling each item three times means labeling a third as many items.

![RMSE vs. budget under three kinds of label noise](figures/label_noise.png)

*__Figure 10. Noisy labels cost precision, not validity, and on MQM one rating each for more items beats several ratings each for fewer.__ RMSE of BACON's estimate of the population mean against the clean mean (100 repetitions per point; lower is better). Darker lines mean more noise, or more raters per item on MQM. The insets give the range of empirical 95% confidence-interval coverage and the largest absolute bias in each panel.*

Three things happen:

1. **The estimate stays essentially unbiased.** Bias never exceeds 0.02 on the native score scale, and coverage stays at 0.91–0.98, even when 30% of the essay labels are flipped.[^noise]
2. **Noise inflates error gradually.** RMSE rises steadily with the noise level, and a larger budget pays for it: going from 5% to 20% of items labeled roughly halves the RMSE at every noise level.
3. **Label more items once rather than fewer items several times.** On MQM, with the total rating budget fixed, one rater per item gives an RMSE of 0.054 at the 20% budget, against 0.064 with two raters and 0.073 with three. Averaging several raters reduces noise *within* each item, but it shrinks the number of *items* the estimator learns from, and for a population estimate the number of items matters more. Redundant labeling makes more sense when the deliverable is the item-level scores themselves.

## 8. Experiment 4: What if the pool is not like the labeled items?

The guarantees in Section 3 assume the human labels are a random sample of the same pool we report on. In practice, it is tempting to reuse a calibrated model on a new cohort, a new content domain, or a new system. To see what happens then, we train the outcome model on all groups but one and test it on the held-out group. We do this across student grade levels (PERSUADE), across website domains (university vs. commercial-bank sites in WebDesign), and across translation systems (MQM).

![Residual bias and R² vs. ρ under leave-one-group-out shift](figures/shift.png)

*__Figure 11. A model moved to a new population becomes biased, and the bias can be large.__ Left: average residual (human minus model) on the held-out group, which is exactly the error a "predict and average" pipeline would report as truth. Right: held-out $R^2$ (filled circles) and Spearman ρ (open diamonds). Colors indicate the dataset.*

Two lessons follow.

**Shift creates systematic bias, not just noise.** A model trained mostly on machine translations scores the held-out *human* translations 1.12 error points too harshly on average (roughly 60% of a within-group standard deviation), and its $R^2$ drops to −0.86. The model transferred to commercial-bank websites is off by 0.43 points. That kind of offset doesn't average away with more unlabeled data. This is the failure mode the bias-correction term was designed for. If you draw even a small human sample *from the new population*, term ② measures this offset and removes it, however badly the model transfers. The cost shows up as extra variance, not bias.

**Ordering survives better than levels.** Rank correlation stays between 0.52 and 0.74 under every shift, even where $R^2$ goes negative. A transferred model may still sort items reasonably well while getting their absolute scores badly wrong. The asymmetry is also informative: transferring *to* the cleaner, more homogeneous group (grade 11, university sites) is far easier than the reverse.

## 9. Can we trust the item-level scores?

So far we've focused on population summaries, where the bias correction provides a guarantee. But the outcome model also produces a calibrated **surrogate score for every item**, and people will want to use those scores directly, for example to flag weak essays or triage translations. These item scores have *no* bias correction. They are only as good as the model.

To measure how good that is, we set aside a locked 20% of items with human labels, calibrate on a fraction $\eta$ of the rest, and score each fit on the locked set. We repeat this over 20 random calibration draws.

![Held-out R² and Spearman vs. budget, with worst-case draws](figures/item_level.png)

*__Figure 12. Item-level scores improve with budget, rank better than they predict, and can occasionally fail at small budgets.__ The scores are measured on a locked 20% human-labeled test set and summarized over 20 calibration draws. Filled orange shows the median $R^2$, open triangles the worst draw, and black diamonds the Spearman ρ.*

- **PERSUADE** improves steadily, reaching $R^2 = 0.69$ and $\rho = 0.83$ at 30%. The typical error (RMSE 0.60) is about half that of a constant predictor (1.09). Even with only 5% of essays labeled (187), the calibrated model ($R^2 = 0.51$, $\rho = 0.74$) beats the raw eight-judge average ($0.36$, $0.60$).
- **MQM** levels off almost immediately at $R^2 \approx 0.37$ and $\rho \approx 0.65$. More labels barely help. The limit is how much item-level signal the judges carry, and how noisy the human target itself is.
- **WebDesign** is unstable at small budgets. With 10% or less of sites labeled, 7 of 240 fits (counting each outcome and draw) have *negative* held-out $R^2$, as low as −7.5 for a single outcome (the plot shows −2.19 averaged over the six outcomes). From 20% on, every fit is positive.

Across all three tasks, **ranking is more reliable than absolute scoring**: Spearman ρ exceeds $R^2$ everywhere. Before using item-level scores, we recommend checking four things:

1. Keep a locked human-labeled validation set drawn from the target population, and require a task-specific error threshold.
2. Refit on several calibration draws and look at the *worst* case, not the average.
3. Audit residuals by subgroup and under plausible shifts, as in Section 8.
4. Send items outside the calibration data, and any high-stakes individual decision, to human review.

Treat item-level scores as tools for triage, flagging, and auditing, not as a source of truth. For a deliverable like MQM's, they support population-level estimates and human-in-the-loop triage, not autonomous labeling.

## 10. Beyond the mean

**Quantiles.** The same augmented-estimating-equation idea applies to any summary defined by an estimating equation. For the $\tau$-quantile, the indicator $\mathbb 1\{Y \le t\}$ plays the role of $Y$, and a model of the conditional distribution plays the role of $\hat f$. We model that distribution by shifting the empirical distribution of cross-fitted residuals around each item's predicted mean, apply the correction at every threshold, and invert the result.

![MSE change for quantile estimation](figures/quantiles.png)

*__Figure 13. Calibrated quantile estimates beat the sample quantile in 15 of 16 settings.__ Percent change in MSE relative to the sample quantile of the human labels (100 repetitions per row; negative is better). On WebDesign we estimate the median of each outcome, and on MQM the median and 75th percentile.[^q25]*

On WebDesign, the calibrated median wins in all 12 outcome-by-budget cells, with MSE reductions of 4–49%, and the largest gains come at the tighter 10% budget. On MQM it wins 5 of 6 quantile-by-budget cells (including the Q25 cells omitted from the plot). The exception is the 75th percentile at 10%, where it is 9% worse. Coverage was 94–100%. We also tried an ordered-logit model of the distribution, but it wasn't competitive and its coverage in the tails was weak.

**Adaptive sampling.** Uniform sampling is the safe default, but it isn't the most efficient choice. The variance formula in Section 3 says the residual term dominates, which suggests spending labels where the model is *least* certain. Indeed, if items are labeled with probabilities $e(x)$ that average to the budget $\eta$, the variance is minimized when

$$
e(x) \;\propto\; \sigma_f(x) = \sqrt{\mathbb E\big[(Y - f(X))^2 \mid X = x\big]},
$$

that is, label each item with probability proportional to the model's typical error on items like it (the proof is a single Cauchy–Schwarz step). This suggests a two-stage design. First, label a uniform pilot sample and fit the outcome model. Then learn a model that predicts which items are hard, label more of them, and reweight each label by $1/e(x)$ so the estimate stays unbiased. We have tested this only in a **synthetic** setting built on the real PERSUADE embeddings, with outcomes simulated so that the noise grows along one embedding direction. There, with 40% of items labeled and a 15% pilot, the two-stage estimator's MSE was about half that of uniform BACON at the strongest noise level, and more than ten times lower than the plain sample mean. We have not yet validated it on real human labels. Adaptive designs also bring their own risks, such as extreme weights and subgroups that rarely get sampled [10, 11].

## What we take away

AI judges are cheap, tireless, and correlated with human judgment. That is exactly what a survey statistician wants from an auxiliary measurement, and it is not what you want from ground truth. If you keep a small random sample of human labels as the anchor, the judges' biases stop mattering for population-level claims, and a learned combination of judges and item features shrinks the error bars by roughly a factor of $\sqrt{1-R^2}$. Our experiments show where that factor is large (essays and web design, where the items themselves carry strong signal), where it is modest (translation), and where it collapses (overfit models at tiny budgets).

The guarantees cover population summaries, not individual items. Item-level surrogate scores are useful for ranking and triage, but they inherit the outcome model's errors, and they can become systematically biased when the population shifts. In deployment we recommend logging judge and prompt versions, monitoring residuals on fresh human labels, and recalibrating periodically.

Several questions remain open. Can conformal methods give item-level scores honest uncertainty? Do adaptive sampling designs hold up on real labels without hiding failures in subgroups? And does this recipe carry over to video, mobile interfaces, and the evaluation of agents, where both "items" and "judges" are harder to define?

---

## Acknowledgments

We used LLM-based assistants for coding, data cleaning, literature search, and drafting. All of that work was reviewed and verified by us. LLMs are also the objects of study here, serving as the judges we calibrate. All three datasets are previously released and de-identified, and we collected no new human-subject data.

This article is based on our paper *BACON: Budgeted Human Calibration for Modeling and Evaluation with Multiple AI Judges* by Lei Shi, Anlan Zhang, Rita Lyu, Zhengmian Hu, Tong Yu, David Arbour, Avi Feller, and Ritwik Sinha. There you will find the full experimental details, the WebDesign per-outcome results, the per-system MQM tables, and the proofs.

## Notes

[^orth]: The precise statement is for the augmented estimating equation $\frac{S(Y-\mu(X))}{\pi(X)} + \mu(X) - \theta = 0$, where $S$ indicates whether an item is labeled and $\pi(X)$ is its labeling probability. With uniform sampling, $\pi = n/N$, and solving this equation gives the two-term estimator above. The equation is *Neyman-orthogonal*: to first order, small errors in $\mu$ don't move the solution. This is why a learned, regularized model can be plugged in without biasing the estimate.

[^folds]: Our experiments use between two and five folds. With very few labels, fewer folds leave more data for each fit.

[^theory]: Formally, we need the target to be the unique root of the population estimating equation, labeling probabilities bounded away from zero, labels missing at random given $X$, a nonsingular derivative of the estimating equation, nuisance estimates that converge, and standard empirical-process conditions. The asymptotic variance has the sandwich form $A^{-1} B A^{-\top}$. For the population mean, it reduces to the familiar form used in the code snippet.

[^hurdle]: For MQM, the way uncertainty is encoded turned out to matter. Between 57% and 67% of segments have *zero* variance across LLM runs. Encoding variance as $\log(\mathrm{Var} + 10^{-8})$ therefore creates an artificial cliff at about −18.4, and a ridge model on that feature does worse than a constant on one human-translation system ($R^2 = -0.14$). Switching to $\sqrt{\mathrm{Var}}$ plus a "has variance" indicator, and using the hurdle model, fixes this ($R^2 = 0.24$).

[^pca]: The number of embedding principal components matters less than you might fear. With 32, 64, or 128 components, the full model beats embeddings alone on every task. PERSUADE and MQM keep improving up to 128 components, while WebDesign is flat from 32 to 64 and declines at 128. We use 64 as a compact common setting, not as a tuned optimum.

[^noise]: The bias correction is linear in the labels. Zero-mean label noise therefore adds variance without adding bias. Noise that is *systematically* skewed, such as raters who are consistently harsh, would be a different matter, because then the "human" target itself has moved.

[^q25]: The MQM 25th-percentile cells are omitted from the plot because their MSEs are on the order of $10^{-5}$ or smaller (many segments have zero errors), so percentage changes there aren't meaningful. The calibrated estimator had the lower MSE in both of those cells.

## References

1. Crossley, S. A., Tian, Y., Baffour, P., Franklin, A., Benner, M., & Boser, U. (2024). A large-scale corpus for assessing written argumentation: PERSUADE 2.0. *Assessing Writing*, 61, 100865.
2. Freitag, M., Foster, G., Grangier, D., Ratnakar, V., Tan, Q., & Macherey, W. (2021). Experts, errors, and context: A large-scale study of human evaluation for machine translation. *Transactions of the ACL*, 9, 1460–1474. https://aclanthology.org/2021.tacl-1.87/
3. Miniukovich, A., & Figl, K. (2023). The effect of prototypicality on webpage aesthetics, usability, and trustworthiness. *International Journal of Human-Computer Studies*, 179, 103103. https://doi.org/10.1016/j.ijhcs.2023.103103
4. Cassel, C. M., Särndal, C.-E., & Wretman, J. H. (1976). Some results on generalized difference estimation and generalized regression estimation for finite populations. *Biometrika*, 63(3), 615–620.
5. Särndal, C.-E., Swensson, B., & Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer.
6. Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-powered inference. *Science*, 382(6671), 669–674. See also PPI++ (Angelopoulos, Duchi & Zrnic) and cross-prediction-powered inference (Zrnic & Candès, *PNAS* 2024).
7. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
8. Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training. *ICCV*, 11975–11986.
9. Northcutt, C. G., Athalye, A., & Mueller, J. (2021). Pervasive label errors in test sets destabilize machine learning benchmarks. *NeurIPS Datasets and Benchmarks Track*. https://openreview.net/forum?id=XccDXrDNLek
10. Li, P., Zrnic, T., & Candès, E. (2025). Robust sampling for active statistical inference. *NeurIPS 38*.
11. Hamilton, M., Lai, J., Zhao, W., Maji, S., & Sheldon, D. R. (2025). Active measurement: Efficient estimation at scale. *NeurIPS 38*.

Related work on LLM judges and panels of judges includes Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, and Verga et al. (2024), *Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models*. Those works use LLM judgments directly or aggregate them with fixed rules. BACON instead learns the aggregation against human labels and keeps the human sample as the reference.
