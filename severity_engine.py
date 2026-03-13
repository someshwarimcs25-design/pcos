class SeverityEngine:
    """
    Assesses PCOS severity based on follicle count detected in ultrasound images.
    """
    def __init__(self):
        # Thresholds based on follicle count
        # These are customizable based on clinical standards
        self.thresholds = {
            "Normal": (0, 4),
            "Mild PCOS": (5, 10),
            "Moderate PCOS": (11, 15),
            "Severe PCOS": (16, 20),
            "Very Severe PCOS": (21, float('inf'))
        }

    def assess_severity(self, follicle_count, avg_area=0.0, peripheral_ratio=0.0, pcos_prob=0.0):
        """
        Returns the severity level, a brief recommendation, and additional context.
        """
        severity = "Unknown"
        for level, (min_c, max_c) in self.thresholds.items():
            if min_c <= follicle_count <= max_c:
                severity = level
                break
        
        # Override severity if ML model dictates High PCOS probability but moderate count
        if pcos_prob > 0.8 and severity in ["Normal", "Mild"]:
             severity = "Moderate"
             
        recommendations = {
            "Normal": "No significant evidence of PCOS follicles found. Continue regular monitoring.",
            "Mild": "Mild follicle count detected. Consult a physician for symptomatic correlation.",
            "Moderate": "Moderate/Suspicious feature set observed (high peripheral ratio or count). Further diagnostic tests (hormonal profile) may be needed.",
            "Severe": "High follicle count detected consistent with severe PCOS. Clinical intervention recommended.",
            "Very Severe": "Very high follicle count detected. Urgent consultation with an endocrinologist/gynecologist advised."
        }
        
        return {
            "count": follicle_count,
            "severity": severity,
            "recommendation": recommendations.get(severity, "Consult a specialist for a detailed clinical assessment.")
        }


# Example usage:
# engine = SeverityEngine()
# report = engine.assess_severity(15)
# print(report)
