import pandas as pd


def build_market_basket_rules(df: pd.DataFrame, min_support: float = 0.02, min_confidence: float = 0.3, max_products: int = 30) -> pd.DataFrame:
    """
    Builds association rules using mlxtend.
    Falls back to pair co-occurrence rules if mlxtend fails.
    """
    try:
        from mlxtend.frequent_patterns import apriori, association_rules

        top_products = (
            df.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(max_products)
            .index
        )

        basket_df = df[df["Description"].isin(top_products)].copy()

        basket = (
            basket_df.groupby(["InvoiceNo", "Description"])["Quantity"]
            .sum()
            .unstack()
            .fillna(0)
        )

        # pandas 2.1+ safe replacement for deprecated DataFrame.applymap
        basket = basket.map(lambda x: 1 if x > 0 else 0)

        frequent_itemsets = apriori(
            basket.astype(bool),
            min_support=min_support,
            use_colnames=True,
        )

        if frequent_itemsets.empty:
            return pd.DataFrame(columns=["Antecedents", "Consequents", "Support", "Confidence", "Lift"])

        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence,
        )

        if rules.empty:
            return pd.DataFrame(columns=["Antecedents", "Consequents", "Support", "Confidence", "Lift"])

        result = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
        result["Antecedents"] = result["antecedents"].apply(lambda x: ", ".join(list(x)))
        result["Consequents"] = result["consequents"].apply(lambda x: ", ".join(list(x)))
        result["Support"] = result["support"].round(4)
        result["Confidence"] = result["confidence"].round(4)
        result["Lift"] = result["lift"].round(4)

        return result[["Antecedents", "Consequents", "Support", "Confidence", "Lift"]].sort_values("Lift", ascending=False)

    except Exception:
        return simple_pair_rules(df, max_products=max_products)


def simple_pair_rules(df: pd.DataFrame, max_products: int = 30) -> pd.DataFrame:
    top_products = (
        df.groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(max_products)
        .index
    )

    basket_df = df[df["Description"].isin(top_products)]
    invoice_products = basket_df.groupby("InvoiceNo")["Description"].apply(lambda x: sorted(set(x)))

    pair_counts = {}
    product_counts = {}
    total_baskets = len(invoice_products)

    for products in invoice_products:
        for p in products:
            product_counts[p] = product_counts.get(p, 0) + 1
        for i in range(len(products)):
            for j in range(i + 1, len(products)):
                pair = (products[i], products[j])
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

    rows = []
    for (a, b), count in pair_counts.items():
        support = count / total_baskets if total_baskets else 0
        confidence = count / product_counts.get(a, 1)
        lift = confidence / (product_counts.get(b, 1) / total_baskets) if total_baskets else 0
        rows.append(
            {
                "Antecedents": a,
                "Consequents": b,
                "Support": round(support, 4),
                "Confidence": round(confidence, 4),
                "Lift": round(lift, 4),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["Antecedents", "Consequents", "Support", "Confidence", "Lift"])

    return pd.DataFrame(rows).sort_values("Lift", ascending=False).head(20)
