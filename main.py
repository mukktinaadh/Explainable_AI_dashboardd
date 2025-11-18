import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import shap
from lime import lime_tabular
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*70)
print("EXPLAINABLE AI DASHBOARD")
print("SHAP + LIME + Feature Importance")
print("="*70 + "\n")

class ExplainableAI:
    def __init__(self):
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None

    def generate_data(self, n_samples=2000):
        """Generate synthetic loan approval dataset"""
        np.random.seed(42)

        # Features
        age = np.random.normal(40, 12, n_samples)
        income = np.random.lognormal(10.5, 0.5, n_samples)
        credit_score = np.random.normal(700, 80, n_samples)
        debt_to_income = np.random.beta(2, 5, n_samples)
        employment_years = np.random.exponential(5, n_samples)
        num_credit_accounts = np.random.poisson(8, n_samples)
        credit_utilization = np.random.beta(3, 7, n_samples)
        num_late_payments = np.random.poisson(1, n_samples)

        df = pd.DataFrame({
            'age': age,
            'income': income,
            'credit_score': credit_score,
            'debt_to_income_ratio': debt_to_income,
            'employment_years': employment_years,
            'num_credit_accounts': num_credit_accounts,
            'credit_utilization': credit_utilization,
            'num_late_payments': num_late_payments
        })

        # Target: loan approval (1) or rejection (0)
        # Complex rule-based target
        approval_score = (
            (df['credit_score'] > 650) * 30 +
            (df['income'] > 50000) * 25 +
            (df['debt_to_income_ratio'] < 0.4) * 20 +
            (df['employment_years'] > 2) * 15 +
            (df['num_late_payments'] < 2) * 10 +
            np.random.normal(0, 5, n_samples)
        )

        df['approved'] = (approval_score > 50).astype(int)

        print("📊 Dataset Generated:")
        print(f"   Samples: {n_samples}")
        print(f"   Features: {len(df.columns) - 1}")
        print(f"   Approval Rate: {df['approved'].mean():.1%}\n")

        return df

    def train_model(self, df):
        """Train ML model"""
        X = df.drop('approved', axis=1)
        y = df['approved']

        self.feature_names = X.columns.tolist()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Train model
        print("🤖 Training Model...")
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            random_state=42
        )
        self.model.fit(self.X_train, self.y_train)

        # Evaluate
        y_pred = self.model.predict(self.X_test)
        accuracy = accuracy_score(self.y_test, y_pred)

        print(f"✅ Model Trained")
        print(f"   Accuracy: {accuracy:.2%}\n")

        return accuracy

    def shap_explanations(self):
        """Generate SHAP explanations"""
        print("🔍 Computing SHAP Values...")

        # Create SHAP explainer
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(self.X_test)

        # If binary classification, take positive class
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        # Summary plot
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # 1. SHAP summary plot
        plt.sca(axes[0, 0])
        shap.summary_plot(
            shap_values, 
            self.X_test, 
            feature_names=self.feature_names,
            show=False,
            plot_size=(8, 6)
        )
        axes[0, 0].set_title('SHAP Feature Importance', fontsize=14, fontweight='bold')

        # 2. SHAP bar plot (mean absolute SHAP value)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': mean_abs_shap
        }).sort_values('importance', ascending=True)

        axes[0, 1].barh(feature_importance['feature'], feature_importance['importance'])
        axes[0, 1].set_xlabel('Mean |SHAP Value|', fontsize=12)
        axes[0, 1].set_title('Average Feature Impact', fontsize=14, fontweight='bold')
        axes[0, 1].grid(alpha=0.3)

        # 3. Individual prediction explanation (waterfall plot)
        # Select an interesting instance (rejected applicant)
        rejected_indices = np.where(self.y_test.values == 0)[0]
        if len(rejected_indices) > 0:
            sample_idx = rejected_indices[0]

            # Create waterfall-style explanation
            shap_vals = shap_values[sample_idx]
            base_value = explainer.expected_value
            # Robustly handle expected_value which may be a scalar, 1-element
            # array, or multi-class array. Use the positive-class value when
            # available, otherwise fall back to the first element or scalar.
            if isinstance(base_value, np.ndarray):
                if base_value.size > 1:
                    base_value = base_value[1]
                else:
                    base_value = base_value[0]
            elif isinstance(base_value, (list, tuple)):
                if len(base_value) > 1:
                    base_value = base_value[1]
                else:
                    base_value = base_value[0]

            # Sort by absolute SHAP value
            sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:5]

            axes[1, 0].barh(
                [self.feature_names[i] for i in sorted_idx],
                [shap_vals[i] for i in sorted_idx],
                color=['red' if v < 0 else 'green' for v in [shap_vals[i] for i in sorted_idx]]
            )
            axes[1, 0].axvline(0, color='black', linestyle='--', linewidth=1)
            axes[1, 0].set_xlabel('SHAP Value', fontsize=12)
            axes[1, 0].set_title(f'Individual Explanation (Sample {sample_idx} - Rejected)', 
                               fontsize=14, fontweight='bold')
            axes[1, 0].grid(alpha=0.3)

        # 4. SHAP dependence plot for top feature
        top_feature_idx = np.argmax(mean_abs_shap)
        top_feature = self.feature_names[top_feature_idx]

        scatter = axes[1, 1].scatter(
            self.X_test[top_feature],
            shap_values[:, top_feature_idx],
            c=self.X_test[top_feature],
            cmap='viridis',
            alpha=0.6
        )
        axes[1, 1].axhline(0, color='black', linestyle='--', linewidth=1)
        axes[1, 1].set_xlabel(f'{top_feature}', fontsize=12)
        axes[1, 1].set_ylabel('SHAP Value', fontsize=12)
        axes[1, 1].set_title(f'SHAP Dependence: {top_feature}', 
                            fontsize=14, fontweight='bold')
        axes[1, 1].grid(alpha=0.3)
        plt.colorbar(scatter, ax=axes[1, 1])

        plt.suptitle('SHAP Explanations Dashboard', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('shap_explanations.png', dpi=300, bbox_inches='tight')
        print("✓ SHAP visualizations saved: shap_explanations.png\n")

        return shap_values

    def lime_explanations(self):
        """Generate LIME explanations"""
        print("🔍 Computing LIME Explanations...")

        # Create LIME explainer
        explainer = lime_tabular.LimeTabularExplainer(
            self.X_train.values,
            feature_names=self.feature_names,
            class_names=['Rejected', 'Approved'],
            mode='classification'
        )

        # Explain a rejected instance
        rejected_indices = np.where(self.y_test.values == 0)[0]
        if len(rejected_indices) == 0:
            print("No rejected instances to explain")
            return

        sample_idx = rejected_indices[0]
        instance = self.X_test.iloc[sample_idx].values

        # Get explanation
        exp = explainer.explain_instance(
            instance,
            self.model.predict_proba,
            num_features=8
        )

        # Visualize
        fig = exp.as_pyplot_figure()
        plt.title('LIME Explanation (Rejected Applicant)', 
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('lime_explanation.png', dpi=300, bbox_inches='tight')
        plt.close()

        print("✓ LIME visualization saved: lime_explanation.png\n")

        # Print text explanation
        print("  LIME Feature Contributions:")
        for feat, weight in exp.as_list():
            print(f"    {feat}: {weight:+.3f}")
        print()

    def permutation_importance_analysis(self):
        """Compute permutation importance"""
        print("🔍 Computing Permutation Importance...")

        perm_importance = permutation_importance(
            self.model, self.X_test, self.y_test,
            n_repeats=10, random_state=42
        )

        # Sort features
        indices = perm_importance.importances_mean.argsort()[::-1]

        # Plot
        plt.figure(figsize=(10, 6))
        plt.barh(
            [self.feature_names[i] for i in indices],
            perm_importance.importances_mean[indices],
            xerr=perm_importance.importances_std[indices]
        )
        plt.xlabel('Permutation Importance', fontsize=12)
        plt.title('Permutation Feature Importance', fontsize=14, fontweight='bold')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('permutation_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Permutation importance saved: permutation_importance.png\n")
        plt.close()

def main():
    # Initialize XAI system
    xai = ExplainableAI()

    # Generate data
    df = xai.generate_data(n_samples=2000)

    # Train model
    accuracy = xai.train_model(df)

    # Generate explanations
    print("="*70)
    print("GENERATING EXPLANATIONS")
    print("="*70 + "\n")

    # SHAP
    shap_values = xai.shap_explanations()

    # LIME
    xai.lime_explanations()

    # Permutation importance
    xai.permutation_importance_analysis()

    # Summary
    print("="*70)
    print("EXPLAINABILITY SUMMARY")
    print("="*70)
    print("\n✅ Multiple explanation methods computed:")
    print("   • SHAP: Game-theoretic feature attribution")
    print("   • LIME: Local interpretable surrogate models")
    print("   • Permutation Importance: Model-agnostic ranking")
    print("\n📊 Visualizations generated:")
    print("   • shap_explanations.png")
    print("   • lime_explanation.png")
    print("   • permutation_importance.png")
    print("\n🎯 Regulatory Compliance:")
    print("   • EU AI Act: Explainable by design")
    print("   • GDPR: Right to explanation")
    print("   • Fair lending laws: Decision transparency")
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    main()
