"""
main.py
=======
Milestone 4 — خادم FastAPI
Multiple Sclerosis (MS) Clinical Decision-Support & Evidence-Synthesis Platform

نقطتا نهاية فقط، كما حُدِّد في خطة العمل:
  - GET  /health   : فحص جاهزية الخدمة (بدون أي معطيات مريض).
  - POST /analyze  : يستقبل حالة سريرية بصيغة `schemas.ClinicalCase` (JSON)،
                      ينفّذ خط الأنابيب الكامل رباعي المراحل، ويُعيد
                      `pipeline.ClinicalSynthesisReport`.

بالإضافة إلى:
  - GET  /          : يخدم `index.html` (الواجهة التفاعلية الخفيفة).

ضوابط السلامة المطبّقة في هذه الطبقة:
  - لا يُقبل أي حقل خارج مخطط `ClinicalCase` (extra='forbid' في Milestone 1)،
    فتُرفض أي محاولة لإدخال بيانات تعريفية شخصية تلقائياً عند التحقق.
  - أخطاء التحقق (pydantic.ValidationError) تُعاد كـ 422 مع تفاصيل الحقول
    فقط — لا تسريب لأي تفاصيل تنفيذ داخلية.
  - أي استثناء غير متوقع يُسجَّل بالكامل في السجلات الخادمة فقط، بينما يحصل
    العميل على رسالة خطأ عامة آمنة (لا تفاصيل تتبّع المكدس/الاستثناء الداخلي).
  - مهلة زمنية قصوى صريحة لكامل الاستدعاء (`PIPELINE_TIMEOUT_SECONDS`) تمنع
    تعليق الطلب إلى أجل غير مسمى عند تعطّل شبكي متسلسل.
  - لا يوجد أي قرار تشخيصي أو علاجي يصدر عن هذا الخادم؛ هو واجهة نقل فقط
    لمخرجات `pipeline.py` كما هي، متضمنةً تأكيد مرجعية الطبيب المعالج.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Dict

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import ValidationError

from schemas import SCHEMA_VERSION, ClinicalCase, parse_clinical_case
from knowledge_engine import (
    DEFAULT_CONFIG,
    FabricatedIdentifierError,
    KnowledgeEngineError,
)
from pipeline import ClinicalSynthesisReport, run_full_pipeline

# ============================================================================
# إعداد التسجيل (Logging) — لا تُسجَّل أي بيانات مريض خام في السجلات؛ فقط
# معرّف الحالة المجهول (case_id) ومعلومات تشغيلية.
# ============================================================================

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ms_platform.main")

PIPELINE_TIMEOUT_SECONDS: float = float(os.environ.get("PIPELINE_TIMEOUT_SECONDS", "45"))
INDEX_HTML_PATH = Path(__file__).parent / "index.html"

app = FastAPI(
    title="MS Clinical Decision-Support & Evidence-Synthesis Platform",
    description=(
        "منصة دعم قرار سريري وتوليف أدلة للتصلب المتعدد. أداة معلوماتية مساعدة "
        "للطبيب المعالج فقط؛ لا تُصدر تشخيصاً أو قراراً علاجياً نهائياً."
    ),
    version=SCHEMA_VERSION,
)


# ============================================================================
# GET /health
# ============================================================================

@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """
    فحص جاهزية بسيط وسريع — لا يستدعي أي مصدر خارجي (لتفادي بطء أو فشل فحص
    الجاهزية بسبب تعطّل مصدر بحثي خارجي لا علاقة له بصحة الخدمة ذاتها).
    """
    return {
        "status": "ok",
        "service": "ms-cdss-platform",
        "schema_version": SCHEMA_VERSION,
        "pipeline_timeout_seconds": PIPELINE_TIMEOUT_SECONDS,
    }


# ============================================================================
# POST /analyze
# ============================================================================

@app.post("/analyze", response_model=ClinicalSynthesisReport)
async def analyze(payload: Dict[str, Any] = Body(...)) -> ClinicalSynthesisReport:
    """
    يستقبل جسم طلب مطابق لمخطط `ClinicalCase` (راجع schemas.py)، وينفّذ خط
    الأنابيب الكامل. عند أي خطأ تحقق بنيوي (حقل ناقص/نوع خاطئ/حقل دخيل) تُعاد
    استجابة 422 مع تفاصيل الحقول المتأثرة فقط.
    """
    try:
        case: ClinicalCase = parse_clinical_case(payload)
    except ValidationError as exc:
        # include_context=False: تستبعد كائنات ValueError الخام التي يضعها
        # pydantic في ctx لأي validator مخصص — هذه الكائنات غير قابلة للتسلسل
        # إلى JSON، وتركها يُسقط الاستجابة بخطأ 500 عند التسلسل بدل 422 الصحيح.
        safe_errors = exc.errors(include_context=False, include_url=False)
        logger.info("رُفض طلب /analyze بسبب فشل تحقق بنيوي (case_id غير معروف بعد): %d خطأ/أخطاء", len(safe_errors))
        raise HTTPException(
            status_code=422,
            detail={
                "message": "فشل التحقق من بنية بيانات الحالة السريرية.",
                "errors": safe_errors,
            },
        ) from exc

    logger.info("بدء تحليل الحالة: %s", case.case_id)

    try:
        report = await asyncio.wait_for(
            run_full_pipeline(case, DEFAULT_CONFIG),
            timeout=PIPELINE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        logger.error("انتهت المهلة الزمنية لخط الأنابيب للحالة %s بعد %.1f ثانية.", case.case_id, PIPELINE_TIMEOUT_SECONDS)
        raise HTTPException(
            status_code=504,
            detail=(
                "تجاوز التحليل المهلة الزمنية القصوى المسموحة، على الأرجح بسبب بطء "
                "استجابة أحد المصادر البحثية الخارجية. يرجى إعادة المحاولة لاحقاً."
            ),
        ) from exc
    except FabricatedIdentifierError as exc:
        # خط دفاع داخلي اكتشف تعارضاً بنيوياً في معرّف دليل؛ لا يجوز إطلاقاً
        # إرجاع نتيجة قد تحتوي معرّفاً غير موثوق للطبيب المعالج.
        logger.critical("حارس مكافحة الاختلاق أوقف الاستجابة للحالة %s: %s", case.case_id, exc)
        raise HTTPException(
            status_code=500,
            detail=(
                "تم إيقاف هذا التحليل داخلياً بسبب تعارض في بيانات أحد المصادر "
                "المرجعية. لم تُعرَض أي نتيجة لتفادي عرض استشهاد غير موثوق."
            ),
        ) from exc
    except KnowledgeEngineError as exc:
        logger.error("خطأ غير متوقع في طبقة الاسترجاع المعرفي للحالة %s: %s", case.case_id, exc)
        raise HTTPException(
            status_code=502,
            detail="تعذّر إكمال الاسترجاع البحثي الخارجي بالكامل. يرجى إعادة المحاولة لاحقاً.",
        ) from exc
    except Exception as exc:  # noqa: BLE001 — حاجز أخير يمنع تسريب تفاصيل تنفيذ داخلية للعميل
        logger.exception("خطأ داخلي غير متوقع أثناء معالجة الحالة %s.", case.case_id)
        raise HTTPException(
            status_code=500,
            detail="حدث خطأ داخلي غير متوقع أثناء التحليل. تم تسجيل التفاصيل من جهة الخادم.",
        ) from exc

    logger.info(
        "اكتمل تحليل الحالة %s — فشل مصدر واحد على الأقل: %s",
        case.case_id, report.retrieval_had_source_failures,
    )
    return report


# ============================================================================
# GET / — خدمة الواجهة التفاعلية (index.html)
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=500, detail="ملف الواجهة index.html غير موجود في مسار التشغيل.")
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


# ============================================================================
# معالج أخطاء عام احتياطي (Fallback Exception Handler)
# ============================================================================

@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc: Exception) -> JSONResponse:  # type: ignore[override]
    """حاجز أخير على مستوى التطبيق كاملاً: أي استثناء لم تُمسكه معالجة محلية
    يُسجَّل بالكامل من جهة الخادم ويُعاد للعميل برسالة عامة آمنة فقط."""
    logger.exception("استثناء غير مُدار على مستوى التطبيق في المسار %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "حدث خطأ داخلي غير متوقع. تم تسجيل التفاصيل من جهة الخادم."},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        reload=bool(os.environ.get("DEV_RELOAD", "")),
    )
