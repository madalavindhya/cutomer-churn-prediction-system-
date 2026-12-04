# Viva Questions and Answers

1. **What is customer churn?**  A customer discontinuing or not renewing a service. This project predicts the provided `Churn` label.
2. **Why predict churn?**  It helps a company identify customers who may need timely retention outreach and understand risk patterns.
3. **What is the target column?**  `churn`, with `Churn` encoded as 1 and `Not Churn` as 0.
4. **Why is `customer_id` excluded?**  It is an identifier, not meaningful behavior; using it can create spurious patterns and expose unnecessary customer data.
5. **How were missing numeric values handled?**  Impossible numeric values were converted to missing and a median imputer learned its values on training data only.
6. **How were missing categorical values handled?**  Missing or unrecognized values are normalized as `Unknown`; the pipeline also includes a most-frequent categorical imputer.
7. **How were invalid values detected?**  Tenure outside 0-120 months, negative charges, support calls outside 0-90, and late payments outside 0-6 were treated as invalid.
8. **Were outliers deleted?**  No. They were measured with the IQR rule and reported; valid high charges or service use may carry useful churn information.
9. **Why use a pipeline?**  It ensures cleaning, feature creation, imputation, encoding, scaling, and classification happen in a fixed reproducible order at both training and serving time.
10. **How was data leakage prevented?**  The stratified split happens before fitting. Every imputer, encoder, and scaler is fitted only through the training portion of the sklearn pipeline.
11. **How is average monthly spending calculated?**  Total charges divided by tenure; zero tenure maps safely to 0, and a missing input remains missing for imputation.
12. **How is tenure categorized?**  New is 0-6 months, short-term is 7-24, medium-term is 25-48, and long-term is over 48 months.
13. **How is service usage measured?**  The sum of subscribed internet, phone, tech support, and streaming indicators.
14. **What does the loyalty indicator mean?**  At least 24 months of tenure combined with a one- or two-year contract, a simple retention proxy.
15. **Which classifiers were trained?**  Logistic Regression, Random Forest, and Gradient Boosting.
16. **Why compare multiple classifiers?**  Their decision boundaries and bias/variance behavior differ; comparison avoids assuming one model is best in advance.
17. **What is precision?**  Of customers predicted to churn, the fraction who actually churned.
18. **What is recall?**  Of actual churners, the fraction correctly identified. Missing a likely churner can mean missing a retention opportunity.
19. **What is F1-score?**  The harmonic mean of precision and recall, balancing false alarms and missed churners.
20. **What does ROC-AUC measure?**  How well the model ranks positive examples above negative examples across classification thresholds.
21. **Why not select only by accuracy?**  Accuracy can conceal poor detection of the churn class, especially when classes are imbalanced; this project scores F1, ROC-AUC, and recall.
22. **Why was Logistic Regression selected?**  It had the highest composite score (0.6630), F1 0.5909, ROC-AUC 0.7690, and recall 0.6842 on the holdout set.
23. **What does the confusion matrix show?**  Counts of actual versus predicted classes. For the selected model it is `[[145, 60], [30, 65]]` with class order non-churn then churn.
24. **What does FastAPI do here?**  It validates request JSON, loads the serialized model once during startup, and exposes health and prediction routes.
25. **What is Pydantic used for?**  It validates request fields and numeric bounds and returns clear HTTP 422 responses for invalid input.
26. **Why use Docker?**  It packages the API, dependencies, and model into a repeatable image that can run consistently across compatible hosts.
27. **Why run as a non-root user in Docker?**  It follows least privilege and reduces the impact of a process compromise.
28. **What is CI?**  Continuous Integration automatically checks code changes through dependency installation, linting, compilation, tests, model loading, and image build.
29. **What is CD in this project?**  After successful validation of a push to `main`, the workflow publishes versioned image tags to GHCR.
30. **Why are pull requests not published?**  They build the Docker image to validate it, but only trusted `main` pushes receive package-write permission and publish images.
31. **How does the workflow authenticate to GHCR?**  It uses the repository-scoped GitHub Actions `GITHUB_TOKEN` with `packages: write`, not a hard-coded token.
32. **What image tags are published?**  `latest` and a unique `sha-<commit>` tag, allowing both convenient pulls and commit-specific traceability.
33. **What is Git used for?**  It records source changes as commits and provides a history that GitHub Actions can validate and deploy.
34. **How do you prove a change triggered the workflow?**  Push the version change to `main`, then inspect its commit SHA and job status in GitHub Actions.
35. **How do you verify the deployed image?**  Pull the published tag, run the container, check `/health` reports the new version, and compare the container image ID/digest to the workflow output.