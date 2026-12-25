from django.db import models


class AuditReport(models.Model):
    class DocType(models.TextChoices):
        OFFER = "offer_letter", "Offer Letter"
        RENTAL = "rental_agreement", "Rental Agreement"
        NDA = "nda", "NDA"
        FREELANCE = "freelance_contract", "Freelance Contract"

    title = models.CharField(max_length=200)
    doc_type = models.CharField(max_length=30, choices=DocType.choices)
    uploaded_file = models.FileField(upload_to="uploads/")
    preview_image = models.ImageField(upload_to="uploads/", blank=True)
    safety_score = models.PositiveSmallIntegerField()
    total_clauses = models.PositiveIntegerField()
    red_flag_count = models.PositiveIntegerField(default=0)
    caution_count = models.PositiveIntegerField(default=0)
    safe_count = models.PositiveIntegerField(default=0)
    executive_summary = models.TextField(blank=True)
    email_subject = models.CharField(max_length=255, blank=True)
    email_body = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.title


class ClauseFinding(models.Model):
    report = models.ForeignKey(AuditReport, on_delete=models.CASCADE, related_name="findings")
    clause_index = models.PositiveIntegerField()
    original_text = models.TextField()
    risk_level = models.CharField(max_length=10)
    confidence = models.FloatField()
    plain_explanation = models.TextField(blank=True)
    suggested_rewrite = models.TextField(blank=True)
    extracted_signals = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["clause_index"]

    def __str__(self):
        return f"{self.report} #{self.clause_index} ({self.risk_level})"