FUSION_WEIGHTS = {
    "clinical": 0.80,
    "lifestyle": 0.20
}

def apply_fusion_logic(self, clinical_prob, lifestyle_prob, clinical_input=None):

    base_fusion_score = (
        self.clinical_weight * clinical_prob +
        self.lifestyle_weight * lifestyle_prob
    )

    return {
        "base_fusion_score": float(base_fusion_score)
    }