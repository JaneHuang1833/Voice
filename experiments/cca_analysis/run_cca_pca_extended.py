#!/usr/bin/env python3
"""
Canonical Correlation Analysis (CCA) for Earnings Call Analysis
Exploring the relationship between executive emotions (X) and market reactions (Y)
"""

import pandas as pd
import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
from datetime import datetime
import logging
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended/cca_experiment.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)

# Paths
DATA_PATH = "/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended"
OUTPUT_PATH = "/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended"


class CCAExperiment:
    """CCA Experiment Manager"""

    def __init__(self):
        self.X_df = None
        self.Y_df = None
        self.X_features = None
        self.Y_features = None
        self.X_scaled = None
        self.Y_scaled = None
        self.scaler_X = StandardScaler()
        self.scaler_Y = StandardScaler()
        self.best_model = None
        self.best_n_components = None
        self.best_score = -np.inf
        self.results = []

    def load_data(self):
        """Load X and Y datasets"""
        logger.info("Loading datasets...")

        self.X_df = pd.read_csv(f"{DATA_PATH}/dataset_X.csv")
        self.Y_df = pd.read_csv(f"{DATA_PATH}/dataset_Y.csv")

        logger.info(f"Dataset X shape: {self.X_df.shape}")
        logger.info(f"Dataset Y shape: {self.Y_df.shape}")

        # Verify alignment
        assert (self.X_df['meeting_id'] == self.Y_df['meeting_id']).all(), "Datasets not aligned!"
        logger.info("✓ Datasets aligned")

        # Extract features
        metadata_cols = ['meeting_id']
        self.X_features = self.X_df.drop(metadata_cols, axis=1)
        self.Y_features = self.Y_df.drop(metadata_cols, axis=1)

        logger.info(f"X features: {self.X_features.shape[1]}")
        logger.info(f"Y features: {self.Y_features.shape[1]}")

        # Standardize features
        self.X_scaled = self.scaler_X.fit_transform(self.X_features)
        self.Y_scaled = self.scaler_Y.fit_transform(self.Y_features)

        logger.info("✓ Features standardized")

    def explore_n_components(self, max_components=None):
        """Explore different numbers of canonical components"""
        logger.info("\n" + "="*80)
        logger.info("EXPLORING NUMBER OF CANONICAL COMPONENTS")
        logger.info("="*80)

        if max_components is None:
            max_components = min(self.X_features.shape[1], self.Y_features.shape[1])

        logger.info(f"Testing n_components from 1 to {max_components}")

        for n_comp in range(1, max_components + 1):
            logger.info(f"\n--- Testing n_components = {n_comp} ---")

            # Fit CCA
            cca = CCA(n_components=n_comp, max_iter=1000)

            try:
                cca.fit(self.X_scaled, self.Y_scaled)

                # Transform data
                X_c, Y_c = cca.transform(self.X_scaled, self.Y_scaled)

                # Calculate canonical correlations
                canonical_corrs = []
                for i in range(n_comp):
                    corr, _ = pearsonr(X_c[:, i], Y_c[:, i])
                    canonical_corrs.append(corr)

                avg_corr = np.mean(canonical_corrs)

                # Cross-validation score
                kfold = KFold(n_splits=5, shuffle=True, random_state=42)
                cv_scores = []

                for train_idx, val_idx in kfold.split(self.X_scaled):
                    X_train, X_val = self.X_scaled[train_idx], self.X_scaled[val_idx]
                    Y_train, Y_val = self.Y_scaled[train_idx], self.Y_scaled[val_idx]

                    cca_cv = CCA(n_components=n_comp, max_iter=1000)
                    cca_cv.fit(X_train, Y_train)

                    X_c_val, Y_c_val = cca_cv.transform(X_val, Y_val)

                    # Calculate correlation on validation set
                    val_corrs = []
                    for i in range(n_comp):
                        corr, _ = pearsonr(X_c_val[:, i], Y_c_val[:, i])
                        val_corrs.append(corr)

                    cv_scores.append(np.mean(val_corrs))

                cv_mean = np.mean(cv_scores)
                cv_std = np.std(cv_scores)

                logger.info(f"Canonical correlations: {[f'{c:.4f}' for c in canonical_corrs]}")
                logger.info(f"Average canonical correlation: {avg_corr:.4f}")
                logger.info(f"CV score: {cv_mean:.4f} ± {cv_std:.4f}")

                # Store results
                result = {
                    'n_components': n_comp,
                    'canonical_correlations': canonical_corrs,
                    'avg_canonical_corr': avg_corr,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'model': cca
                }
                self.results.append(result)

                # Update best model
                if cv_mean > self.best_score:
                    self.best_score = cv_mean
                    self.best_n_components = n_comp
                    self.best_model = cca
                    logger.info(f"★ New best model! CV score: {cv_mean:.4f}")

            except Exception as e:
                logger.error(f"Error with n_components={n_comp}: {e}")
                continue

        logger.info(f"\n{'='*80}")
        logger.info(f"BEST MODEL: n_components = {self.best_n_components}, CV score = {self.best_score:.4f}")
        logger.info(f"{'='*80}\n")

    def analyze_best_model(self):
        """Detailed analysis of the best model"""
        logger.info("\n" + "="*80)
        logger.info("ANALYZING BEST MODEL")
        logger.info("="*80)

        if self.best_model is None:
            logger.error("No best model found!")
            return

        # Transform data with best model
        X_c, Y_c = self.best_model.transform(self.X_scaled, self.Y_scaled)

        logger.info(f"\nCanonical variates shape: X_c={X_c.shape}, Y_c={Y_c.shape}")

        # Calculate canonical correlations
        canonical_corrs = []
        for i in range(self.best_n_components):
            corr, pval = pearsonr(X_c[:, i], Y_c[:, i])
            canonical_corrs.append((corr, pval))
            logger.info(f"Canonical correlation {i+1}: {corr:.4f} (p-value: {pval:.4e})")

        # Analyze loadings (weights)
        logger.info("\n--- X Loadings (Emotion Features) ---")
        X_loadings = self.best_model.x_weights_

        for i in range(self.best_n_components):
            logger.info(f"\nCanonical Component {i+1}:")
            loadings = pd.DataFrame({
                'feature': self.X_features.columns,
                'loading': X_loadings[:, i]
            }).sort_values('loading', key=abs, ascending=False)

            logger.info(f"Top 5 features:")
            for idx, row in loadings.head(5).iterrows():
                logger.info(f"  {row['feature']}: {row['loading']:.4f}")

        logger.info("\n--- Y Loadings (Market Reaction Features) ---")
        Y_loadings = self.best_model.y_weights_

        for i in range(self.best_n_components):
            logger.info(f"\nCanonical Component {i+1}:")
            loadings = pd.DataFrame({
                'feature': self.Y_features.columns,
                'loading': Y_loadings[:, i]
            }).sort_values('loading', key=abs, ascending=False)

            logger.info(f"Top features:")
            for idx, row in loadings.iterrows():
                logger.info(f"  {row['feature']}: {row['loading']:.4f}")

        # Calculate explained variance
        logger.info("\n--- Variance Explained ---")

        # For X
        X_var_explained = []
        for i in range(self.best_n_components):
            var = np.var(X_c[:, i]) / np.sum(np.var(self.X_scaled, axis=0))
            X_var_explained.append(var)
            logger.info(f"X canonical variate {i+1} explains {var*100:.2f}% of X variance")

        # For Y
        Y_var_explained = []
        for i in range(self.best_n_components):
            var = np.var(Y_c[:, i]) / np.sum(np.var(self.Y_scaled, axis=0))
            Y_var_explained.append(var)
            logger.info(f"Y canonical variate {i+1} explains {var*100:.2f}% of Y variance")

        return {
            'X_c': X_c,
            'Y_c': Y_c,
            'canonical_corrs': canonical_corrs,
            'X_loadings': X_loadings,
            'Y_loadings': Y_loadings,
            'X_var_explained': X_var_explained,
            'Y_var_explained': Y_var_explained
        }

    def predict_market_reactions(self):
        """Use CCA to predict market reactions from emotions"""
        logger.info("\n" + "="*80)
        logger.info("PREDICTION ANALYSIS")
        logger.info("="*80)

        # Transform to canonical space
        X_c, Y_c = self.best_model.transform(self.X_scaled, self.Y_scaled)

        # Predict Y from X using canonical variates
        # Y_pred = X_c @ Y_c.T @ Y_c @ inv(Y_c.T @ Y_c)
        # Simplified: use linear regression in canonical space
        from sklearn.linear_model import LinearRegression

        predictions = {}

        for i, y_col in enumerate(self.Y_features.columns):
            logger.info(f"\nPredicting: {y_col}")

            # Use canonical variates to predict
            lr = LinearRegression()
            lr.fit(X_c, self.Y_scaled[:, i])
            y_pred = lr.predict(X_c)

            # Calculate metrics
            mse = mean_squared_error(self.Y_scaled[:, i], y_pred)
            r2 = r2_score(self.Y_scaled[:, i], y_pred)
            corr, pval = pearsonr(self.Y_scaled[:, i], y_pred)

            logger.info(f"  R² score: {r2:.4f}")
            logger.info(f"  Correlation: {corr:.4f} (p-value: {pval:.4e})")
            logger.info(f"  MSE: {mse:.4f}")

            predictions[y_col] = {
                'y_true': self.Y_scaled[:, i],
                'y_pred': y_pred,
                'r2': r2,
                'corr': corr,
                'pval': pval,
                'mse': mse
            }

        return predictions

    def save_results(self, analysis_results, predictions):
        """Save all results to CSV files"""
        logger.info("\n" + "="*80)
        logger.info("SAVING RESULTS")
        logger.info("="*80)

        import os
        os.makedirs(OUTPUT_PATH, exist_ok=True)

        # 1. Save canonical variates
        X_c = analysis_results['X_c']
        Y_c = analysis_results['Y_c']

        canonical_df = self.X_df[['meeting_id']].copy()

        for i in range(self.best_n_components):
            canonical_df[f'X_canonical_{i+1}'] = X_c[:, i]
            canonical_df[f'Y_canonical_{i+1}'] = Y_c[:, i]

        canonical_file = f"{OUTPUT_PATH}/cca_canonical_variates.csv"
        canonical_df.to_csv(canonical_file, index=False)
        logger.info(f"✓ Saved canonical variates to: {canonical_file}")

        # 2. Save loadings
        X_loadings_df = pd.DataFrame(
            analysis_results['X_loadings'],
            index=self.X_features.columns,
            columns=[f'Component_{i+1}' for i in range(self.best_n_components)]
        )
        X_loadings_file = f"{OUTPUT_PATH}/cca_X_loadings.csv"
        X_loadings_df.to_csv(X_loadings_file)
        logger.info(f"✓ Saved X loadings to: {X_loadings_file}")

        Y_loadings_df = pd.DataFrame(
            analysis_results['Y_loadings'],
            index=self.Y_features.columns,
            columns=[f'Component_{i+1}' for i in range(self.best_n_components)]
        )
        Y_loadings_file = f"{OUTPUT_PATH}/cca_Y_loadings.csv"
        Y_loadings_df.to_csv(Y_loadings_file)
        logger.info(f"✓ Saved Y loadings to: {Y_loadings_file}")

        # 3. Save canonical correlations
        corr_df = pd.DataFrame({
            'Component': [f'Component_{i+1}' for i in range(self.best_n_components)],
            'Canonical_Correlation': [c[0] for c in analysis_results['canonical_corrs']],
            'P_Value': [c[1] for c in analysis_results['canonical_corrs']],
            'X_Variance_Explained': analysis_results['X_var_explained'],
            'Y_Variance_Explained': analysis_results['Y_var_explained']
        })
        corr_file = f"{OUTPUT_PATH}/cca_canonical_correlations.csv"
        corr_df.to_csv(corr_file, index=False)
        logger.info(f"✓ Saved canonical correlations to: {corr_file}")

        # 4. Save predictions
        pred_df = self.Y_df[['meeting_id']].copy()

        Y_true_all = self.scaler_Y.inverse_transform(self.Y_scaled)
        Y_pred_all = np.column_stack([predictions[c]['y_pred'] for c in self.Y_features.columns])
        # Inverse transform predictions via scaling manually
        Y_pred_orig = Y_pred_all * self.scaler_Y.scale_ + self.scaler_Y.mean_

        for i, y_col in enumerate(self.Y_features.columns):
            pred_df[f'{y_col}_true'] = Y_true_all[:, i]
            pred_df[f'{y_col}_pred'] = Y_pred_orig[:, i]

        pred_file = f"{OUTPUT_PATH}/cca_predictions.csv"
        pred_df.to_csv(pred_file, index=False)
        logger.info(f"✓ Saved predictions to: {pred_file}")

        # 5. Save prediction metrics
        metrics_df = pd.DataFrame([
            {
                'Target': y_col,
                'R2_Score': pred_data['r2'],
                'Correlation': pred_data['corr'],
                'P_Value': pred_data['pval'],
                'MSE': pred_data['mse']
            }
            for y_col, pred_data in predictions.items()
        ])
        metrics_file = f"{OUTPUT_PATH}/cca_prediction_metrics.csv"
        metrics_df.to_csv(metrics_file, index=False)
        logger.info(f"✓ Saved prediction metrics to: {metrics_file}")

        # 6. Save model comparison results
        comparison_df = pd.DataFrame(self.results)
        comparison_file = f"{OUTPUT_PATH}/cca_model_comparison.csv"
        comparison_df[['n_components', 'avg_canonical_corr', 'cv_mean', 'cv_std']].to_csv(
            comparison_file, index=False
        )
        logger.info(f"✓ Saved model comparison to: {comparison_file}")

        logger.info(f"\n✓ All results saved to: {OUTPUT_PATH}/")

    def generate_report(self, analysis_results, predictions):
        """Generate detailed experiment report"""
        logger.info("\n" + "="*80)
        logger.info("GENERATING REPORT")
        logger.info("="*80)

        report = []
        report.append("# CCA Experiment Report: Earnings Call Emotion Analysis")
        report.append(f"\n**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\n**Analyst**: Automated CCA Pipeline")
        report.append("\n" + "="*80 + "\n")

        # Executive Summary
        report.append("## Executive Summary\n")
        report.append(f"This report presents the results of Canonical Correlation Analysis (CCA) ")
        report.append(f"exploring the relationship between executive emotions during earnings call ")
        report.append(f"Q&A sessions and subsequent stock market reactions.\n")
        report.append(f"- **Dataset Size**: {len(self.X_df)} meetings")
        report.append(f"- **X Features**: {self.X_features.shape[1]} emotion/audio features")
        report.append(f"- **Y Features**: {self.Y_features.shape[1]} market reaction features")
        report.append(f"- **Best Model**: {self.best_n_components} canonical components")
        report.append(f"- **Best CV Score**: {self.best_score:.4f}\n")

        # Methodology
        report.append("## Methodology\n")
        report.append("### Canonical Correlation Analysis (CCA)\n")
        report.append("CCA finds linear combinations of X and Y variables that are maximally correlated. ")
        report.append("It identifies latent patterns that link executive emotions to market reactions.\n")
        report.append("**Key Steps**:")
        report.append("1. Standardized all features (zero mean, unit variance)")
        report.append("2. Tested n_components from 1 to min(X_features, Y_features)")
        report.append("3. Used 5-fold cross-validation to select optimal number of components")
        report.append("4. Analyzed canonical correlations, loadings, and variance explained")
        report.append("5. Built prediction models using canonical variates\n")

        # Model Selection Results
        report.append("## Model Selection Results\n")
        report.append("| n_components | Avg Canonical Corr | CV Mean | CV Std |")
        report.append("|--------------|-------------------|---------|--------|")
        for result in self.results:
            report.append(f"| {result['n_components']} | "
                         f"{result['avg_canonical_corr']:.4f} | "
                         f"{result['cv_mean']:.4f} | "
                         f"{result['cv_std']:.4f} |")
        report.append("")

        # Best Model Analysis
        report.append(f"## Best Model Analysis (n_components = {self.best_n_components})\n")

        report.append("### Canonical Correlations\n")
        report.append("| Component | Correlation | P-Value | Significance |")
        report.append("|-----------|-------------|---------|--------------|")
        for i, (corr, pval) in enumerate(analysis_results['canonical_corrs']):
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "ns"
            report.append(f"| Component {i+1} | {corr:.4f} | {pval:.4e} | {sig} |")
        report.append("\n*Significance: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant*\n")

        # Variance Explained
        report.append("### Variance Explained\n")
        report.append("| Component | X Variance | Y Variance |")
        report.append("|-----------|------------|------------|")
        for i in range(self.best_n_components):
            report.append(f"| Component {i+1} | "
                         f"{analysis_results['X_var_explained'][i]*100:.2f}% | "
                         f"{analysis_results['Y_var_explained'][i]*100:.2f}% |")
        report.append("")

        # Top Loadings
        report.append("### Top Feature Loadings\n")

        for i in range(self.best_n_components):
            report.append(f"#### Component {i+1}\n")

            report.append("**X Features (Emotions)**:\n")
            X_loadings = pd.DataFrame({
                'feature': self.X_features.columns,
                'loading': analysis_results['X_loadings'][:, i]
            }).sort_values('loading', key=abs, ascending=False)

            report.append("| Feature | Loading |")
            report.append("|---------|---------|")
            for idx, row in X_loadings.head(10).iterrows():
                report.append(f"| {row['feature']} | {row['loading']:.4f} |")
            report.append("")

            report.append("**Y Features (Market Reactions)**:\n")
            Y_loadings = pd.DataFrame({
                'feature': self.Y_features.columns,
                'loading': analysis_results['Y_loadings'][:, i]
            }).sort_values('loading', key=abs, ascending=False)

            report.append("| Feature | Loading |")
            report.append("|---------|---------|")
            for idx, row in Y_loadings.iterrows():
                report.append(f"| {row['feature']} | {row['loading']:.4f} |")
            report.append("")

        # Prediction Results
        report.append("## Prediction Results\n")
        report.append("Using canonical variates to predict market reactions:\n")
        report.append("| Target Variable | R² Score | Correlation | P-Value | MSE |")
        report.append("|----------------|----------|-------------|---------|-----|")
        for y_col, pred_data in predictions.items():
            report.append(f"| {y_col} | "
                         f"{pred_data['r2']:.4f} | "
                         f"{pred_data['corr']:.4f} | "
                         f"{pred_data['pval']:.4e} | "
                         f"{pred_data['mse']:.4f} |")
        report.append("")

        # Interpretation
        report.append("## Interpretation\n")

        # Find best predicted variable
        best_pred = max(predictions.items(), key=lambda x: x[1]['r2'])
        report.append(f"### Key Findings\n")
        report.append(f"1. **Best Predicted Variable**: {best_pred[0]} (R² = {best_pred[1]['r2']:.4f})")
        report.append(f"2. **Strongest Canonical Correlation**: {analysis_results['canonical_corrs'][0][0]:.4f}")

        # Identify key emotion features
        top_emotion = X_loadings.iloc[0]
        report.append(f"3. **Most Important Emotion Feature**: {top_emotion['feature']} (loading = {top_emotion['loading']:.4f})")

        report.append("\n### Business Implications\n")
        report.append("The CCA analysis reveals systematic relationships between executive emotions ")
        report.append("during earnings calls and subsequent market reactions. Key insights:\n")

        if best_pred[1]['r2'] > 0.1:
            report.append(f"- **Strong Predictive Power**: The model explains {best_pred[1]['r2']*100:.1f}% ")
            report.append(f"  of variance in {best_pred[0]}, suggesting emotions are informative signals.")
        else:
            report.append(f"- **Moderate Predictive Power**: The model explains {best_pred[1]['r2']*100:.1f}% ")
            report.append(f"  of variance, indicating emotions are one of many factors affecting markets.")

        report.append("\n- **Canonical Components**: The identified components represent latent patterns ")
        report.append("  linking emotional states to market outcomes.")

        report.append("\n### Limitations\n")
        report.append("1. CCA assumes linear relationships; non-linear patterns may exist")
        report.append("2. Correlation does not imply causation")
        report.append("3. Market reactions are influenced by many factors beyond emotions")
        report.append("4. Sample size limited to 514 meetings")

        report.append("\n## Conclusion\n")
        report.append(f"The CCA analysis successfully identified {self.best_n_components} canonical components ")
        report.append(f"with an average cross-validation score of {self.best_score:.4f}. ")
        report.append("The results demonstrate measurable relationships between executive emotions ")
        report.append("and market reactions, providing insights for investors and analysts.\n")

        report.append("## Files Generated\n")
        report.append("1. `cca_canonical_variates.csv` - Canonical variate scores for each meeting")
        report.append("2. `cca_X_loadings.csv` - Feature loadings for X (emotions)")
        report.append("3. `cca_Y_loadings.csv` - Feature loadings for Y (market reactions)")
        report.append("4. `cca_canonical_correlations.csv` - Canonical correlations and variance explained")
        report.append("5. `cca_predictions.csv` - Predicted vs actual market reactions")
        report.append("6. `cca_prediction_metrics.csv` - Prediction performance metrics")
        report.append("7. `cca_model_comparison.csv` - Comparison of different n_components")
        report.append("8. `cca_experiment_report.md` - This report")
        report.append("9. `cca_experiment.log` - Detailed execution log\n")

        report.append("---")
        report.append(f"\n*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")

        # Save report
        report_text = "\n".join(report)
        report_file = f"{OUTPUT_PATH}/cca_experiment_report.md"
        with open(report_file, 'w') as f:
            f.write(report_text)

        logger.info(f"✓ Report saved to: {report_file}")

        return report_text

    def run_experiment(self):
        """Run complete CCA experiment"""
        logger.info("\n" + "="*80)
        logger.info("STARTING CCA EXPERIMENT")
        logger.info("="*80)
        logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        # Step 1: Load data
        self.load_data()

        # Step 2: Explore n_components
        max_comp = min(self.X_features.shape[1], self.Y_features.shape[1], 10)
        self.explore_n_components(max_components=max_comp)

        # Step 3: Analyze best model
        analysis_results = self.analyze_best_model()

        # Step 4: Make predictions
        predictions = self.predict_market_reactions()

        # Step 5: Save results
        self.save_results(analysis_results, predictions)

        # Step 6: Generate report
        report = self.generate_report(analysis_results, predictions)

        logger.info("\n" + "="*80)
        logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
        logger.info("="*80)
        logger.info(f"Results saved to: {OUTPUT_PATH}/")
        logger.info(f"Report: {OUTPUT_PATH}/cca_experiment_report.md")
        logger.info(f"Log: cca_experiment.log\n")

        return report


def main():
    """Main execution"""
    experiment = CCAExperiment()
    report = experiment.run_experiment()
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80)
    print(f"Best n_components: {experiment.best_n_components}")
    print(f"Best CV score: {experiment.best_score:.4f}")
    print(f"Results saved to: {OUTPUT_PATH}/")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
