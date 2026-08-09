# Payment Recovery Experiment Design

**Status:** design only; not executed. This file contains no experiment result or retention uplift.

## Evidence input

The selected NMF k=7 model assigns 14,503 low-star reviews to **Billing & subscription value**. Of these, 7,962 are VADER-negative: 54.90% within-topic negative share and 23.33% of all VADER-negative reviews in the issue corpus. This identifies a high-scale problem hypothesis; it does not prove that billing causes churn.

## Hypothesis

For eligible users who encounter a payment failure, showing a specific failure reason, immediate retry, an alternative payment method, and a visible support path will increase valid payment recovery within 24 hours without increasing duplicate charges, refunds, or complaints.

## Population and randomization

- **Eligible population:** first qualifying payment-failure event for an account that can renew and can receive the new flow.
- **Exclusions:** suspected fraud, already-cancelled accounts, unsupported processors, staff/test accounts, or telemetry failure.
- **Randomization unit:** user, 1:1; assignment is fixed after the first eligible event to prevent repeat-event contamination.
- **Control:** current generic payment-failure page and recovery path.
- **Treatment:** specific error explanation, one-step retry, alternative payment method, status guidance, and support CTA.
- **Primary analysis:** intent-to-treat; exposure-based analysis is secondary only.

## Metrics

### Primary

- **24-hour payment recovery rate:** share of eligible users completing a valid renewal within 24 hours.

### Secondary

- 7-day renewal success rate.
- Time from failure to successful payment.
- Payment-related support-contact rate.
- 28-day paid status as descriptive follow-up only.

### Guardrails

- Duplicate-charge rate.
- Refund/chargeback rate.
- Involuntary cancellation rate.
- Retry count and payment error rate.
- Crash/load-failure rate.
- Payment-related complaint rate.

## Observation window and sample size

Planning assumptions: 40% control recovery rate, 2 percentage-point absolute MDE, two-sided α=0.05, and 80% power.

- 9,493 users per arm before exclusions.
- 10,547 per arm after a 10% invalid/exclusion allowance.
- **21,094 eligible users total.**
- At least 14 recruitment days plus 7 days for secondary follow-up.

The sample must be recalculated using real baseline rate and traffic before launch.

## Statistical test and decision rule

- Primary test: two-proportion z-test with absolute/relative difference and 95% CI.
- Robustness: pre-specified logistic regression with device, region, and payment-processor covariates.
- Launch criterion: primary p<0.05, 95% CI excludes zero, and every critical guardrail remains within its pre-specified non-inferiority bound.
- Segment results are exploratory; multiple segment tests require FDR control.
- No optional stopping unless a sequential boundary is registered before launch.

## Instrumentation

Minimum events: `payment_failure_eligible`, `experiment_assigned`, `recovery_viewed`, `retry_clicked`, `payment_method_changed`, `payment_success`, `support_opened`, `refund`, and `chargeback`.

QA covers sample-ratio mismatch, pre-treatment balance, assignment/exposure order, cross-device deduplication, processor callback delay, missingness, and independent metric-SQL review.

## Risks

- Short-term novelty may not improve longer-term paid status.
- Device, region, or payment-processor mix may create heterogeneity.
- Delayed processor callbacks may misclassify recovery.
- Repeated failures can double-count users unless the first eligible event locks assignment.
- Stronger retry prompts may increase duplicate charges or complaints, so guardrails are release gates.

## Resume-safe wording

> Designed a user-level payment-recovery A/B test from review-topic evidence, pre-specifying a 24-hour primary metric, 7-day secondary metrics, safety guardrails, and an estimated 21K-user sample requirement.

Do not claim `improved retention`, `increased recovery by X%`, or `statistically significant experiment result` until a real experiment runs and passes review.
