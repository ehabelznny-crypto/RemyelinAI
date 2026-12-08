"""
knowledge_engine.py
====================
Milestone 2 — طبقة الاسترجاع والربط المعرفي
Multiple Sclerosis (MS) Clinical Decision-Support & Evidence-Synthesis Platform

مسؤوليات هذا الملف حصراً:
  1) تمثيل بنيوي لمعايير مرجعية راسخة (McDonald 2017 / AAN / ECTRIMS-EAN) كقواعد
     مُصاغة بلغة الكاتب (paraphrased) دون نسخ نصوص المصادر الأصلية حرفياً، مع حقل
     استشهاد (citation) يبقى `None` ما لم يُزوَّد صراحة من تهيئة موثوقة خارجياً —
     لا يُسمح لأي دالة هنا بتخمين أو اختلاق PMID/DOI.
  2) استرجاع أدلة بحثية حيّة عبر أربعة مصادر خارجية (PubMed / Europe PMC /
     ClinicalTrials.gov / OpenAlex) باستخدام استعلامات HTTP حقيقية غير متزامنة
     (httpx.AsyncClient)، مع:
        - مهلات اتصال صريحة (connect/read timeouts)
        - إعادة محاولة محدودة مع تراجع أسّي (bounded retry + exponential backoff)
        - معالجة شاملة للأخطاء (مهلة/شبكة/حالة HTTP غير 200/JSON تالف) دون
          رفع استثناء غير مُدار يوقف خط الأنابيب بالكامل
        - تجميع جزئي: فشل مصدر واحد لا يُسقط باقي المصادر
  3) ضمان عدم اختلاق أي معرّف (PMID/DOI/NCT): كل معرّف يخرج من هذا الملف إما
     مُستخرج حرفياً من استجابة JSON للمصدر الخارجي، أو `None`. دالة تحقق بنيوية
     `assert_no_fabricated_identifiers` تفرض تطابق صيغة كل معرّف مع نمطه الرسمي
     كخط دفاع إضافي قبل مغادرة هذه الطبقة.

هذا الملف **لا يُصدر أي قرار تشخيصي أو علاجي** ولا يرتّب مستويات الأدلة نهائياً؛
ترتيب الأدلة وربطها بالحالة يقع في pipeline.py، والقرار النهائي للطبيب المعالج.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

import httpx
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("ms_platform.knowledge_engine")

# ============================================================================
# إعدادات عامة (Configuration)
# ============================================================================

class APIConfig:
    """تهيئة مركزية لمهلات الاتصال وسياسة إعادة المحاولة لكل المصادر الخارجية."""
    CONNECT_TIMEOUT_SECONDS: float = 5.0
    READ_TIMEOUT_SECONDS: float = 10.0
    MAX_RETRIES: int = 2
    BACKOFF_BASE_SECONDS: float = 0.75
    MAX_CONCURRENT_REQUESTS: int = 4
    USER_AGENT: str = "MS-CDSS-KnowledgeEngine/1.0 (clinical-decision-support; contact=admin@local)"

    PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    PUBMED_ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    CLINICALTRIALS_SEARCH_URL = "https://clinicaltrials.gov/api/v2/studies"
    OPENALEX_WORKS_URL = "https://api.openalex.org/works"

    def timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.CONNECT_TIMEOUT_SECONDS,
            read=self.READ_TIMEOUT_SECONDS,
            write=self.READ_TIMEOUT_SECONDS,
            pool=self.READ_TIMEOUT_SECONDS,
        )


DEFAULT_CONFIG = APIConfig()

# أنماط تحقق صيغة المعرّفات — خط دفاع بنيوي ضد أي معرّف غير متوافق الشكل
PMID_PATTERN = re.compile(r"^\d{1,9}$")
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")
NCT_PATTERN = re.compile(r"^NCT\d{8}$")


# ============================================================================
# الاستثناءات (Exceptions)
# ============================================================================

class KnowledgeEngineError(Exception):
    """جذر استثناءات هذه الطبقة."""


class SourceUnavailableError(KnowledgeEngineError):
    """فشل الاتصال بمصدر خارجي بعد استنفاد إعادة المحاولات."""

    def __init__(self, source: str, reason: str):
        self.source = source
        self.reason = reason
        super().__init__(f"المصدر '{source}' غير متاح حالياً: {reason}")


class FabricatedIdentifierError(KnowledgeEngineError):
    """يُرفع عند اكتشاف معرّف (PMID/DOI/NCT) لا يطابق صيغته الرسمية — إشارة إلى
    أن قيمة ما لم تُستخرج فعلياً من استجابة مصدر خارجي موثوق."""


# ============================================================================
# التعدادات (Enums)
# ============================================================================

class EvidenceSource(str, Enum):
    PUBMED = "pubmed"
    EUROPE_PMC = "europe_pmc"
    CLINICALTRIALS_GOV = "clinicaltrials_gov"
    OPENALEX = "openalex"
    GUIDELINE = "guideline"


class IdentifierType(str, Enum):
    PMID = "PMID"
    DOI = "DOI"
    NCT = "NCT"
    NONE = "none"


class GuidelineFamily(str, Enum):
    MCDONALD_2017 = "mcdonald_2017"
    AAN = "aan"
    ECTRIMS_EAN = "ectrims_ean"


class StudyRecruitmentStatus(str, Enum):
    RECRUITING = "RECRUITING"
    ACTIVE_NOT_RECRUITING = "ACTIVE_NOT_RECRUITING"
    COMPLETED = "COMPLETED"
    NOT_YET_RECRUITING = "NOT_YET_RECRUITING"
    TERMINATED = "TERMINATED"
    UNKNOWN = "UNKNOWN"


# ============================================================================
# نماذج البيانات (Data Models)
# ============================================================================

class CitationRef(BaseModel):
    """مرجع استشهاد اختياري صِرف. يبقى None ما لم يُزوَّد من تهيئة محرَّرة
    يدوياً أو من مصدر استرجاع حيّ. لا تملأ هذا النموذج بتخمين."""
    pmid: Optional[str] = None
    doi: Optional[str] = None
    source_note: Optional[str] = Field(
        default=None,
        description="ملاحظة عن أصل الاستشهاد (مثال: 'يتطلب تحقق يدوي قبل الاستخدام السريري')."
    )

    @field_validator("pmid")
    @classmethod
    def _check_pmid(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not PMID_PATTERN.match(v):
            raise ValueError("PMID غير مطابق للصيغة الرقمية المتوقعة.")
        return v

    @field_validator("doi")
    @classmethod
    def _check_doi(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not DOI_PATTERN.match(v):
            raise ValueError("DOI غير مطابق لصيغة 10.xxxx/... المتوقعة.")
        return v


class GuidelineCriterion(BaseModel):
    """
    قاعدة/بند مُصاغ بلغة الكاتب يلخّص توصية أو معياراً من مرجعية راسخة، لأغراض
    الربط المنطقي لاحقاً في pipeline.py. هذا تلخيص مفاهيمي عام للمعيار (كيف
    يُستعمل) وليس اقتباساً حرفياً من نص المصدر، وحقل `citation` اختياري ويبقى
    None افتراضياً حتى تُراجَع وتُدخَل يدوياً من نسخة مُتحقق منها من المصدر.
    """
    criterion_id: str
    family: GuidelineFamily
    category: str = Field(..., description="مثال: 'dissemination_in_space', 'dmt_initiation', 'monitoring'")
    statement: str = Field(..., min_length=1, max_length=600)
    citation: Optional[CitationRef] = None
    requires_manual_verification: bool = Field(
        default=True,
        description="علم افتراضي يُبقي أي استخدام سريري لهذا البند مشروطاً بمراجعة بشرية "
                    "للمرجع الأصلي قبل الاعتماد عليه في توثيق رسمي."
    )


class EvidenceItem(BaseModel):
    """
    عنصر دليل واحد قادم من مصدر خارجي حيّ. كل حقل معرّف هنا (pmid/doi/nct_id)
    يُملأ حصراً من الاستجابة الخام للمصدر عبر دوال التحليل (parse_*) في هذا
    الملف؛ لا يوجد أي مسار كودي يُنشئ هذه القيم من نص حر أو توليد نموذج لغوي.
    """
    source: EvidenceSource
    identifier_type: IdentifierType = IdentifierType.NONE
    identifier_value: Optional[str] = None
    title: Optional[str] = Field(default=None, max_length=500)
    publication_year: Optional[int] = Field(default=None, ge=1900, le=2100)
    venue_or_registry: Optional[str] = Field(default=None, max_length=300)
    url: Optional[str] = None
    study_type_or_phase: Optional[str] = None
    recruitment_status: Optional[StudyRecruitmentStatus] = None
    retrieved_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @field_validator("identifier_value")
    @classmethod
    def _no_fabrication_guard(cls, v: Optional[str], info) -> Optional[str]:
        """خط دفاع بنيوي: صيغة المعرّف يجب أن تطابق نوعه المعلَن قبل القبول."""
        if v is None:
            return v
        id_type = info.data.get("identifier_type")
        if id_type == IdentifierType.PMID and not PMID_PATTERN.match(v):
            raise ValueError("قيمة PMID لا تطابق الصيغة الرقمية المتوقعة.")
        if id_type == IdentifierType.DOI and not DOI_PATTERN.match(v):
            raise ValueError("قيمة DOI لا تطابق صيغة 10.xxxx/... المتوقعة.")
        if id_type == IdentifierType.NCT and not NCT_PATTERN.match(v):
            raise ValueError("قيمة NCT لا تطابق صيغة NCTxxxxxxxx المتوقعة.")
        return v


class SourceQueryResult(BaseModel):
    """نتيجة استعلام مصدر واحد — ناجحة جزئياً أو كلياً أو فاشلة، مع شفافية كاملة
    عن الاستعلام المُرسل فعلياً وأي خطأ حدث، دون إخفاء الفشل خلف قائمة فارغة
    صامتة."""
    source: EvidenceSource
    query_sent: str
    succeeded: bool
    items: List[EvidenceItem] = Field(default_factory=list)
    error_message: Optional[str] = None
    http_status: Optional[int] = None


class StructuredQuery(BaseModel):
    """استعلام منظم (وليس نصاً حراً مفتوحاً) لتفادي استرجاع عشوائي غير قابل
    للتدقيق."""
    condition: str = Field(default="multiple sclerosis")
    free_text_terms: List[str] = Field(default_factory=list)
    drug_term: Optional[str] = None
    publication_year_from: Optional[int] = Field(default=None, ge=1990)
    max_results_per_source: int = Field(default=10, ge=1, le=50)

    def to_search_string(self) -> str:
        parts = [self.condition]
        if self.drug_term:
            parts.append(self.drug_term)
        parts.extend(self.free_text_terms)
        return " AND ".join(f"({p})" for p in parts if p)


class AggregatedEvidence(BaseModel):
    """نتيجة التجميع عبر كل المصادر الأربعة لاستعلام واحد."""
    query: StructuredQuery
    per_source_results: List[SourceQueryResult]
    all_items: List[EvidenceItem]
    partial_failure: bool = Field(
        description="True إذا فشل مصدر واحد على الأقل بينما نجح آخرون؛ يجب عرض "
                    "هذا صراحة للطبيب المعالج وليس إخفاؤه."
    )
    all_sources_failed: bool = False


# ============================================================================
# طبقة قاعدة المعايير المرجعية (Guideline Reference Layer)
# ============================================================================
#
# ملاحظة منهجية: البنود أدناه صياغة مفاهيمية مختصرة بلغة الكاتب لما تنص عليه
# هذه المرجعيات من حيث *طريقة استخدام* المعيار (البنية المنطقية)، وليست نقلاً
# حرفياً لنص المصدر. حقل `citation` متروك `None` عمداً: يجب على فريق سريري
# متخصص تعبئته بعد مراجعة النسخة الرسمية المنشورة قبل أي استخدام توثيقي رسمي.

MCDONALD_2017_CRITERIA: List[GuidelineCriterion] = [
    GuidelineCriterion(
        criterion_id="MCD2017-DIS",
        family=GuidelineFamily.MCDONALD_2017,
        category="dissemination_in_space",
        statement=(
            "يُستوفى معيار توزّع المكان عند وجود آفة واحدة على الأقل نموذجية لـMS "
            "في اثنتين أو أكثر من أربع مناطق تشريحية مميزة: حول البطينات "
            "(periventricular)، قشرية/تحت قشرية (cortical/juxtacortical)، تحت "
            "الخيمة (infratentorial)، أو النخاع الشوكي (spinal cord)."
        ),
    ),
    GuidelineCriterion(
        criterion_id="MCD2017-DIT",
        family=GuidelineFamily.MCDONALD_2017,
        category="dissemination_in_time",
        statement=(
            "يُستوفى معيار توزّع الزمن عند التواجد المتزامن لآفات معزِّزة وغير "
            "معزِّزة بالغادولينيوم في أي وقت، أو عند ظهور آفة جديدة على T2 أو "
            "معزِّزة في تصوير متابعة لاحق مقارنة بدراسة أساس، أو عند وجود أعراض "
            "إكلينيكية لنوبتين منفصلتين زمنياً."
        ),
    ),
    GuidelineCriterion(
        criterion_id="MCD2017-CSF",
        family=GuidelineFamily.MCDONALD_2017,
        category="csf_substitution",
        statement=(
            "وجود أضداد قليلة النسيلة خاصة بالسائل الدماغي الشوكي (CSF-specific "
            "OCBs) يمكن أن يُستخدم كبديل جزئي عن معيار توزّع الزمن في سياقات "
            "إكلينيكية محددة (مثال: المتلازمة المعزولة إكلينيكياً) وليس كبديل "
            "عام غير مشروط عن كل معايير التشخيص."
        ),
    ),
    GuidelineCriterion(
        criterion_id="MCD2017-RIS",
        family=GuidelineFamily.MCDONALD_2017,
        category="radiologically_isolated_syndrome",
        statement=(
            "موجودات تصويرية نموذجية لـMS دون أي عرض إكلينيكي مطابق تُصنَّف ضمن "
            "المتلازمة المعزولة شعاعياً (RIS) ولا تُعامل كتشخيص MS مؤكد قائم "
            "بذاته دون تقييم إكلينيكي شامل."
        ),
    ),
]

AAN_PRACTICE_GUIDELINE_RULES: List[GuidelineCriterion] = [
    GuidelineCriterion(
        criterion_id="AAN-INIT-DISCUSS",
        family=GuidelineFamily.AAN,
        category="dmt_initiation",
        statement=(
            "يُوصى بمناقشة بدء علاج معدِّل لسير المرض مع كل مريض يُشخَّص حديثاً "
            "بـMS ناكسة أو متلازمة معزولة إكلينيكياً مع نشاط تصويري موحٍ بخطر "
            "مرتفع، مع مراعاة تفضيلات المريض وملف الأمان."
        ),
    ),
    GuidelineCriterion(
        criterion_id="AAN-MONITOR-SWITCH",
        family=GuidelineFamily.AAN,
        category="monitoring_and_switching",
        statement=(
            "يُوصى بإعادة تقييم الاستجابة العلاجية دورياً (إكلينيكياً وشعاعياً)، "
            "والنظر في تغيير العلاج عند توثيق نشاط مرضي (انتكاسات جديدة أو آفات "
            "جديدة/متضخمة) رغم الالتزام العلاجي الكافي."
        ),
    ),
    GuidelineCriterion(
        criterion_id="AAN-JCV-NATALIZUMAB",
        family=GuidelineFamily.AAN,
        category="safety_monitoring",
        statement=(
            "يُوصى بتقييم خطر اعتلال بيضاء الدماغ متعدد البؤر التقدمي "
            "(PML) دورياً لدى مرضى natalizumab عبر حالة ومؤشر أضداد JCV، "
            "ومدة العلاج، والتاريخ العلاجي المثبط للمناعة السابق."
        ),
    ),
]

ECTRIMS_EAN_GUIDELINE_RULES: List[GuidelineCriterion] = [
    GuidelineCriterion(
        criterion_id="ECTRIMS-EAN-EARLY-HIGH-EFFICACY",
        family=GuidelineFamily.ECTRIMS_EAN,
        category="treatment_strategy",
        statement=(
            "تُناقش إستراتيجية البدء المبكر بعلاج عالي الفعالية مقابل التصعيد "
            "التدريجي بالاستناد إلى مؤشرات النشاط والتنبؤ بسوء الإنذار (مثل عبء "
            "الآفات، النشاط التصويري، وشدة النوبة الأولى) ضمن قرار مشترك مع "
            "المريض."
        ),
    ),
    GuidelineCriterion(
        criterion_id="ECTRIMS-EAN-NFL-MONITORING",
        family=GuidelineFamily.ECTRIMS_EAN,
        category="biomarker_monitoring",
        statement=(
            "يمكن الاستعانة ببروتين الخيوط العصبية الخفيفة (NfL) كمؤشر داعم "
            "(وليس بديلاً) لتقييم النشاط العصبي تحت الإكلينيكي بالتكامل مع "
            "التصوير والفحص السريري، مع التنبه لتأثير العمر ومؤشر كتلة الجسم "
            "على القيمة المرجعية."
        ),
    ),
    GuidelineCriterion(
        criterion_id="ECTRIMS-EAN-PREGNANCY",
        family=GuidelineFamily.ECTRIMS_EAN,
        category="special_population",
        statement=(
            "تخطيط الحمل يستوجب مراجعة ملف أمان العلاج الحالي ومدة الغسيل "
            "اللازمة قبل الحمل لبعض فئات العلاج، ضمن تنسيق مع طبيب التوليد "
            "والأعصاب معاً."
        ),
    ),
]

ALL_GUIDELINE_CRITERIA: List[GuidelineCriterion] = (
    MCDONALD_2017_CRITERIA + AAN_PRACTICE_GUIDELINE_RULES + ECTRIMS_EAN_GUIDELINE_RULES
)


def get_guideline_criteria(
    family: Optional[GuidelineFamily] = None,
    category: Optional[str] = None,
) -> List[GuidelineCriterion]:
    """استرجاع بنود المعايير المرجعية مع تصفية اختيارية بالمرجعية و/أو الفئة."""
    results = ALL_GUIDELINE_CRITERIA
    if family is not None:
        results = [c for c in results if c.family == family]
    if category is not None:
        results = [c for c in results if c.category == category]
    return results


# ============================================================================
# أدوات مساعدة لطبقة HTTP (Retry / Backoff)
# ============================================================================

async def _request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    config: APIConfig,
    **kwargs: Any,
) -> httpx.Response:
    """
    ينفّذ طلب HTTP مع إعادة محاولة محدودة وتراجع أسّي عند أخطاء عابرة
    (مهلة، انقطاع اتصال، حالات 429/5xx). يرفع الاستثناء الأصلي بعد استنفاد
    المحاولات ليُلتقط في طبقة الاستدعاء ويُحوَّل إلى SourceQueryResult فاشل
    بدل إسقاط خط الأنابيب بالكامل.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            response = await client.request(method, url, **kwargs)
            if response.status_code == 429 or response.status_code >= 500:
                raise httpx.HTTPStatusError(
                    f"HTTP {response.status_code}", request=response.request, response=response
                )
            return response
        except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if attempt < config.MAX_RETRIES:
                backoff = config.BACKOFF_BASE_SECONDS * (2 ** attempt)
                logger.warning(
                    "محاولة %s فشلت لـ %s (%s)؛ إعادة محاولة بعد %.2f ثانية.",
                    attempt + 1, url, exc, backoff,
                )
                await asyncio.sleep(backoff)
            else:
                break
    assert last_exc is not None
    raise last_exc


# ============================================================================
# مصدر 1: PubMed (NCBI E-utilities — esearch + esummary)
# ============================================================================

async def search_pubmed(
    query: StructuredQuery,
    client: httpx.AsyncClient,
    config: APIConfig = DEFAULT_CONFIG,
) -> SourceQueryResult:
    search_string = query.to_search_string()
    try:
        esearch_params = {
            "db": "pubmed",
            "term": search_string,
            "retmode": "json",
            "retmax": str(query.max_results_per_source),
            "sort": "relevance",
        }
        esearch_resp = await _request_with_retry(
            client, "GET", config.PUBMED_ESEARCH_URL,
            config=config, params=esearch_params,
            headers={"User-Agent": config.USER_AGENT},
        )
        esearch_resp.raise_for_status()
        esearch_json = esearch_resp.json()
        pmid_list: List[str] = esearch_json.get("esearchresult", {}).get("idlist", [])

        if not pmid_list:
            return SourceQueryResult(
                source=EvidenceSource.PUBMED, query_sent=search_string,
                succeeded=True, items=[], http_status=esearch_resp.status_code,
            )

        esummary_params = {
            "db": "pubmed",
            "id": ",".join(pmid_list),
            "retmode": "json",
        }
        esummary_resp = await _request_with_retry(
            client, "GET", config.PUBMED_ESUMMARY_URL,
            config=config, params=esummary_params,
            headers={"User-Agent": config.USER_AGENT},
        )
        esummary_resp.raise_for_status()
        esummary_json = esummary_resp.json()
        items = _parse_pubmed_esummary(esummary_json, pmid_list)

        return SourceQueryResult(
            source=EvidenceSource.PUBMED, query_sent=search_string,
            succeeded=True, items=items, http_status=esummary_resp.status_code,
        )
    except Exception as exc:  # noqa: BLE001 — يُعاد كخطأ مصدر منضبط وليس كاستثناء مفتوح
        logger.error("فشل استعلام PubMed: %s", exc)
        return SourceQueryResult(
            source=EvidenceSource.PUBMED, query_sent=search_string,
            succeeded=False, items=[], error_message=str(exc),
        )


def _parse_pubmed_esummary(payload: Dict[str, Any], pmid_list: List[str]) -> List[EvidenceItem]:
    """يستخرج العناصر حصراً من حقول JSON الفعلية لاستجابة esummary؛ لا يُنشئ
    أي PMID غير وارد أصلاً في pmid_list المُستخرجة من esearch."""
    result_block = payload.get("result", {})
    items: List[EvidenceItem] = []
    for pmid in pmid_list:
        record = result_block.get(pmid)
        if not record or not isinstance(record, dict):
            continue
        pub_year = None
        pubdate = record.get("pubdate", "")
        year_match = re.search(r"\d{4}", pubdate)
        if year_match:
            pub_year = int(year_match.group(0))
        items.append(
            EvidenceItem(
                source=EvidenceSource.PUBMED,
                identifier_type=IdentifierType.PMID,
                identifier_value=pmid,
                title=record.get("title"),
                publication_year=pub_year,
                venue_or_registry=record.get("fulljournalname") or record.get("source"),
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            )
        )
    return items


# ============================================================================
# مصدر 2: Europe PMC
# ============================================================================

async def search_europe_pmc(
    query: StructuredQuery,
    client: httpx.AsyncClient,
    config: APIConfig = DEFAULT_CONFIG,
) -> SourceQueryResult:
    search_string = query.to_search_string()
    try:
        params = {
            "query": search_string,
            "format": "json",
            "pageSize": str(query.max_results_per_source),
            "resultType": "core",
        }
        resp = await _request_with_retry(
            client, "GET", config.EUROPE_PMC_SEARCH_URL,
            config=config, params=params,
            headers={"User-Agent": config.USER_AGENT},
        )
        resp.raise_for_status()
        payload = resp.json()
        items = _parse_europe_pmc(payload)
        return SourceQueryResult(
            source=EvidenceSource.EUROPE_PMC, query_sent=search_string,
            succeeded=True, items=items, http_status=resp.status_code,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("فشل استعلام Europe PMC: %s", exc)
        return SourceQueryResult(
            source=EvidenceSource.EUROPE_PMC, query_sent=search_string,
            succeeded=False, items=[], error_message=str(exc),
        )


def _parse_europe_pmc(payload: Dict[str, Any]) -> List[EvidenceItem]:
    results = payload.get("resultList", {}).get("result", [])
    items: List[EvidenceItem] = []
    for record in results:
        if not isinstance(record, dict):
            continue
        doi = record.get("doi")
        pmid = record.get("pmid")
        if doi:
            id_type, id_value = IdentifierType.DOI, doi
        elif pmid:
            id_type, id_value = IdentifierType.PMID, pmid
        else:
            id_type, id_value = IdentifierType.NONE, None

        pub_year = None
        if record.get("pubYear"):
            try:
                pub_year = int(record["pubYear"])
            except (ValueError, TypeError):
                pub_year = None

        url = None
        if pmid:
            url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        elif doi:
            url = f"https://doi.org/{doi}"

        try:
            items.append(
                EvidenceItem(
                    source=EvidenceSource.EUROPE_PMC,
                    identifier_type=id_type,
                    identifier_value=id_value,
                    title=record.get("title"),
                    publication_year=pub_year,
                    venue_or_registry=record.get("journalTitle"),
                    url=url,
                )
            )
        except Exception as validation_exc:  # صيغة معرّف غير متوافقة من المصدر نفسه
            logger.warning("تم تجاهل سجل Europe PMC بمعرّف غير متوافق الصيغة: %s", validation_exc)
            continue
    return items


# ============================================================================
# مصدر 3: ClinicalTrials.gov (API v2)
# ============================================================================

async def search_clinicaltrials(
    query: StructuredQuery,
    client: httpx.AsyncClient,
    config: APIConfig = DEFAULT_CONFIG,
) -> SourceQueryResult:
    search_string = query.to_search_string()
    try:
        params = {
            "query.cond": query.condition,
            "pageSize": str(query.max_results_per_source),
        }
        if query.drug_term:
            params["query.intr"] = query.drug_term

        resp = await _request_with_retry(
            client, "GET", config.CLINICALTRIALS_SEARCH_URL,
            config=config, params=params,
            headers={"User-Agent": config.USER_AGENT},
        )
        resp.raise_for_status()
        payload = resp.json()
        items = _parse_clinicaltrials(payload)
        return SourceQueryResult(
            source=EvidenceSource.CLINICALTRIALS_GOV, query_sent=search_string,
            succeeded=True, items=items, http_status=resp.status_code,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("فشل استعلام ClinicalTrials.gov: %s", exc)
        return SourceQueryResult(
            source=EvidenceSource.CLINICALTRIALS_GOV, query_sent=search_string,
            succeeded=False, items=[], error_message=str(exc),
        )


def _parse_clinicaltrials(payload: Dict[str, Any]) -> List[EvidenceItem]:
    studies = payload.get("studies", [])
    items: List[EvidenceItem] = []
    for study in studies:
        if not isinstance(study, dict):
            continue
        protocol = study.get("protocolSection", {})
        ident = protocol.get("identificationModule", {})
        status_module = protocol.get("statusModule", {})
        design_module = protocol.get("designModule", {})

        nct_id = ident.get("nctId")
        if not nct_id:
            continue

        raw_status = status_module.get("overallStatus", "UNKNOWN")
        try:
            recruitment_status = StudyRecruitmentStatus(raw_status)
        except ValueError:
            recruitment_status = StudyRecruitmentStatus.UNKNOWN

        phases = design_module.get("phases", [])
        phase_str = ", ".join(phases) if phases else None

        try:
            items.append(
                EvidenceItem(
                    source=EvidenceSource.CLINICALTRIALS_GOV,
                    identifier_type=IdentifierType.NCT,
                    identifier_value=nct_id,
                    title=ident.get("officialTitle") or ident.get("briefTitle"),
                    venue_or_registry="ClinicalTrials.gov",
                    url=f"https://clinicaltrials.gov/study/{nct_id}",
                    study_type_or_phase=phase_str,
                    recruitment_status=recruitment_status,
                )
            )
        except Exception as validation_exc:
            logger.warning("تم تجاهل سجل ClinicalTrials.gov بمعرّف NCT غير متوافق: %s", validation_exc)
            continue
    return items


# ============================================================================
# مصدر 4: OpenAlex
# ============================================================================

async def search_openalex(
    query: StructuredQuery,
    client: httpx.AsyncClient,
    config: APIConfig = DEFAULT_CONFIG,
) -> SourceQueryResult:
    search_string = query.to_search_string()
    try:
        search_term = " ".join([query.condition, query.drug_term or "", *query.free_text_terms]).strip()
        params = {
            "search": search_term,
            "per_page": str(query.max_results_per_source),
            "mailto": "admin@local",
        }
        resp = await _request_with_retry(
            client, "GET", config.OPENALEX_WORKS_URL,
            config=config, params=params,
            headers={"User-Agent": config.USER_AGENT},
        )
        resp.raise_for_status()
        payload = resp.json()
        items = _parse_openalex(payload)
        return SourceQueryResult(
            source=EvidenceSource.OPENALEX, query_sent=search_string,
            succeeded=True, items=items, http_status=resp.status_code,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("فشل استعلام OpenAlex: %s", exc)
        return SourceQueryResult(
            source=EvidenceSource.OPENALEX, query_sent=search_string,
            succeeded=False, items=[], error_message=str(exc),
        )


def _parse_openalex(payload: Dict[str, Any]) -> List[EvidenceItem]:
    results = payload.get("results", [])
    items: List[EvidenceItem] = []
    for record in results:
        if not isinstance(record, dict):
            continue
        raw_doi = record.get("doi")  # يأتي بصيغة "https://doi.org/10.xxxx/..."
        doi_value = None
        if raw_doi and isinstance(raw_doi, str):
            doi_value = raw_doi.replace("https://doi.org/", "").strip()

        id_type = IdentifierType.DOI if doi_value else IdentifierType.NONE

        host_venue = record.get("primary_location", {}) or {}
        source_info = host_venue.get("source") or {}

        try:
            items.append(
                EvidenceItem(
                    source=EvidenceSource.OPENALEX,
                    identifier_type=id_type,
                    identifier_value=doi_value,
                    title=record.get("title") or record.get("display_name"),
                    publication_year=record.get("publication_year"),
                    venue_or_registry=source_info.get("display_name"),
                    url=record.get("id"),  # معرّف OpenAlex الخاص بالعمل كرابط مرجعي
                )
            )
        except Exception as validation_exc:
            logger.warning("تم تجاهل سجل OpenAlex بمعرّف DOI غير متوافق: %s", validation_exc)
            continue
    return items


# ============================================================================
# طبقة التجميع الموحّدة (Unified Aggregation Layer)
# ============================================================================

def _dedupe_items(items: List[EvidenceItem]) -> List[EvidenceItem]:
    """إزالة التكرار بناءً على (نوع المعرّف، قيمته) عند توفرهما؛ العناصر بلا
    معرّف صريح تُبقى كما هي (لا أساس آمن لمطابقتها)."""
    seen: set = set()
    deduped: List[EvidenceItem] = []
    for item in items:
        if item.identifier_value:
            key = (item.identifier_type, item.identifier_value.lower())
            if key in seen:
                continue
            seen.add(key)
        deduped.append(item)
    return deduped


async def retrieve_evidence(
    query: StructuredQuery,
    config: APIConfig = DEFAULT_CONFIG,
) -> AggregatedEvidence:
    """
    نقطة الدخول الموحّدة: تستعلم المصادر الأربعة بالتوازي (مع تحديد تزامن)،
    تتسامح مع فشل مصدر واحد أو أكثر، وتُرجع شفافية كاملة عن أي فشل جزئي أو
    كلي ليعرضها pipeline.py صراحة للطبيب المعالج بدل إخفائها.
    """
    semaphore = asyncio.Semaphore(config.MAX_CONCURRENT_REQUESTS)

    async def _guarded(coro_factory):
        async with semaphore:
            return await coro_factory

    async with httpx.AsyncClient(timeout=config.timeout()) as client:
        tasks = [
            _guarded(search_pubmed(query, client, config)),
            _guarded(search_europe_pmc(query, client, config)),
            _guarded(search_clinicaltrials(query, client, config)),
            _guarded(search_openalex(query, client, config)),
        ]
        raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    per_source_results: List[SourceQueryResult] = []
    sources_in_order = [
        EvidenceSource.PUBMED, EvidenceSource.EUROPE_PMC,
        EvidenceSource.CLINICALTRIALS_GOV, EvidenceSource.OPENALEX,
    ]
    for source, result in zip(sources_in_order, raw_results):
        if isinstance(result, Exception):
            # حماية إضافية: حتى لو تسرّب استثناء غير متوقع من دالة المصدر،
            # لا يُسمح له بإسقاط التجميع بالكامل.
            logger.error("استثناء غير متوقع أثناء استعلام %s: %s", source.value, result)
            per_source_results.append(
                SourceQueryResult(
                    source=source, query_sent=query.to_search_string(),
                    succeeded=False, items=[], error_message=str(result),
                )
            )
        else:
            per_source_results.append(result)

    all_items: List[EvidenceItem] = []
    for r in per_source_results:
        all_items.extend(r.items)
    all_items = _dedupe_items(all_items)

    succeeded_flags = [r.succeeded for r in per_source_results]
    partial_failure = any(not f for f in succeeded_flags) and any(f for f in succeeded_flags)
    all_sources_failed = all(not f for f in succeeded_flags)

    return AggregatedEvidence(
        query=query,
        per_source_results=per_source_results,
        all_items=all_items,
        partial_failure=partial_failure,
        all_sources_failed=all_sources_failed,
    )


# ============================================================================
# خط الدفاع الأخير ضد الاختلاق (Final Anti-Fabrication Guard)
# ============================================================================

def assert_no_fabricated_identifiers(items: List[EvidenceItem]) -> None:
    """
    فحص بنيوي نهائي قبل تمرير أي عنصر دليل إلى pipeline.py أو الواجهة: يتأكد
    أن كل معرّف يطابق صيغته الرسمية. هذا لا يُثبت أن القيمة "حقيقية" في PubMed
    فعلياً (ذاك مسؤولية طبقة الاسترجاع ذاتها)، لكنه يمنع مرور أي قيمة مُركَّبة
    يدوياً أو ناتجة عن معالجة نصية حرة لاحقة بصيغة غير صيغة المصدر الرسمية.
    """
    for item in items:
        if item.identifier_type == IdentifierType.PMID and item.identifier_value:
            if not PMID_PATTERN.match(item.identifier_value):
                raise FabricatedIdentifierError(
                    f"PMID مشبوه غير مطابق للصيغة: {item.identifier_value!r}"
                )
        if item.identifier_type == IdentifierType.DOI and item.identifier_value:
            if not DOI_PATTERN.match(item.identifier_value):
                raise FabricatedIdentifierError(
                    f"DOI مشبوه غير مطابق للصيغة: {item.identifier_value!r}"
                )
        if item.identifier_type == IdentifierType.NCT and item.identifier_value:
            if not NCT_PATTERN.match(item.identifier_value):
                raise FabricatedIdentifierError(
                    f"معرّف NCT مشبوه غير مطابق للصيغة: {item.identifier_value!r}"
                )


__all__ = [
    "APIConfig",
    "DEFAULT_CONFIG",
    "KnowledgeEngineError",
    "SourceUnavailableError",
    "FabricatedIdentifierError",
    "EvidenceSource",
    "IdentifierType",
    "GuidelineFamily",
    "StudyRecruitmentStatus",
    "CitationRef",
    "GuidelineCriterion",
    "EvidenceItem",
    "SourceQueryResult",
    "StructuredQuery",
    "AggregatedEvidence",
    "MCDONALD_2017_CRITERIA",
    "AAN_PRACTICE_GUIDELINE_RULES",
    "ECTRIMS_EAN_GUIDELINE_RULES",
    "ALL_GUIDELINE_CRITERIA",
    "get_guideline_criteria",
    "search_pubmed",
    "search_europe_pmc",
    "search_clinicaltrials",
    "search_openalex",
    "retrieve_evidence",
    "assert_no_fabricated_identifiers",
]
