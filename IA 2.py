from scipy.stats import mannwhitneyu

# Data for two groups
species_A = [1.45, 1.51, 1.39]
species_B = [1.67, 1.61, 1.71]

# Perform the Mann-Whitney U test
stat, p_value = mannwhitneyu(species_A, species_B, alternative='two-sided')

# Output results
print(f"U-statistic: {stat}")
print(f"P-value: {p_value}")



