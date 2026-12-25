import json
import tempfile
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.core.files import File
from django.core.files.storage import default_storage
from django.db import transaction
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from core.agents import run_full_audit

from .charts import chart_path, generate_summary_chart
from .models import AuditReport, ClauseFinding

ALLOWED_SUFFIXES = {".pdf", ".txt", ".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_API_CHARS = 30_000

SAMPLES = {
    "internship": ("unfair_internship_offer.txt", AuditReport.DocType.OFFER),
    "rental": ("pg_rental_agreement.txt", AuditReport.DocType.RENTAL),
    "freelance": ("fair_freelance_contract.txt", AuditReport.DocType.FREELANCE),
}


def _summary(result):
    counts = result["audit"]["counts"]
    return (
        f"Reviewed {len(result['clauses'])} clauses: {counts['Red Flag']} red flag, "
        f"{counts['Caution']} caution and {counts['Safe']} safe. "
        f"Safety score {result['audit']['safety_score']} out of 100. "
        "This is an automated screen, not legal advice."
    )


@transaction.atomic
def _save_report(result, title, doc_type, file_name):
    audit, email = result["audit"], result["email"]
    preview = result["document"]["preview_image"]
    report = AuditReport.objects.create(
        title=title[:200],
        doc_type=doc_type,
        uploaded_file=file_name,
        preview_image=preview.removeprefix("media/") if preview else "",
        safety_score=audit["safety_score"],
        total_clauses=len(result["clauses"]),
        red_flag_count=audit["counts"]["Red Flag"],
        caution_count=audit["counts"]["Caution"],
        safe_count=audit["counts"]["Safe"],
        executive_summary=_summary(result),
        email_subject=email["subject"][:255],
        email_body=email["body"],
    )
    reviews = {item["clause"]: item for item in audit["flagged_clauses"]}
    ClauseFinding.objects.bulk_create(
        ClauseFinding(
            report=report,
            clause_index=index,
            original_text=item["clause"],
            risk_level=item["label"],
            confidence=item["confidence"],
            plain_explanation=reviews.get(item["clause"], {}).get("explanation", ""),
            suggested_rewrite=reviews.get(item["clause"], {}).get("rewrite", ""),
            extracted_signals=item["signals"],
        )
        for index, item in enumerate(result["clauses"], 1)
    )
    return report


def _handle_audit(request):
    sample = SAMPLES.get(request.POST.get("sample", ""))
    upload = request.FILES.get("document")

    if sample:
        filename, doc_type = sample
        with open(settings.BASE_DIR / "samples" / filename, "rb") as handle:
            file_name = default_storage.save(f"uploads/{filename}", File(handle))
        title = Path(filename).stem.replace("_", " ").title()
    else:
        doc_type = request.POST.get("doc_type")
        if not upload or doc_type not in AuditReport.DocType.values:
            messages.error(request, "Choose a file and a document type.")
            return redirect("home")
        if Path(upload.name).suffix.lower() not in ALLOWED_SUFFIXES or upload.size > MAX_UPLOAD_BYTES:
            messages.error(request, "Upload a PDF, TXT, JPG or PNG file under 10 MB.")
            return redirect("home")
        title = request.POST.get("title", "").strip() or Path(upload.name).stem
        file_name = default_storage.save(f"uploads/{Path(upload.name).name}", upload)

    result = run_full_audit(default_storage.path(file_name), AuditReport.DocType(doc_type).label)
    if not result["ok"]:
        default_storage.delete(file_name)
        messages.error(request, result["error"])
        return redirect("home")

    report = _save_report(result, title, doc_type, file_name)
    generate_summary_chart(report)
    return redirect("report_detail", report_id=report.pk)


def home(request):
    if request.method == "POST":
        return _handle_audit(request)
    return render(request, "auditor/home.html", {
        "doc_types": AuditReport.DocType.choices,
        "recent_reports": AuditReport.objects.all()[:5],
    })


def report_detail(request, report_id):
    report = get_object_or_404(AuditReport, pk=report_id)
    if not chart_path(report.pk).exists():
        generate_summary_chart(report)
    return render(request, "auditor/report_detail.html", {
        "report": report,
        "findings": report.findings.all(),
        "chart_path": f"charts/report_{report.pk}.png",
    })


def history(request):
    reports = AuditReport.objects.all()
    query = request.GET.get("q", "").strip()
    doc_type = request.GET.get("doc_type", "")
    if query:
        reports = reports.filter(title__icontains=query)
    if doc_type in AuditReport.DocType.values:
        reports = reports.filter(doc_type=doc_type)
    return render(request, "auditor/history.html", {
        "reports": reports,
        "doc_types": AuditReport.DocType.choices,
        "query": query,
        "selected_type": doc_type,
    })


@require_POST
def delete_report(request, report_id):
    report = get_object_or_404(AuditReport, pk=report_id)
    chart_path(report.pk).unlink(missing_ok=True)
    for field in (report.uploaded_file, report.preview_image):
        if field:
            field.delete(save=False)
    report.delete()
    messages.success(request, "Report deleted.")
    return redirect("history")


@csrf_exempt
def api_audit_text(request):
    if request.method != "POST":
        return JsonResponse({"error": "Use POST."}, status=405, headers={"Allow": "POST"})
    try:
        payload = json.loads(request.body)
        text = payload["text"].strip()
        doc_type = str(payload.get("doc_type") or "Agreement")[:50]
    except (ValueError, KeyError, TypeError, AttributeError):
        return JsonResponse({"error": "Send JSON with a string 'text' field."}, status=400)
    if not text or len(text) > MAX_API_CHARS:
        return JsonResponse({"error": f"'text' must be 1 to {MAX_API_CHARS} characters."}, status=400)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "input.txt"
        path.write_text(text, encoding="utf-8")
        result = run_full_audit(str(path), doc_type)
    if not result["ok"]:
        return JsonResponse({"error": result["error"]}, status=422)

    return JsonResponse({
        "doc_type": doc_type,
        "summary": _summary(result),
        **result["audit"],
        "clauses": result["clauses"],
        "email": result["email"],
    })