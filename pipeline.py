"""
pipeline.py
===========
Milestone 3 — خط أنابيب التحليل والتوليف (رباعي المراحل)
Multiple Sclerosis (MS) Clinical Decision-Support & Evidence-Synthesis Platform

المراحل الأربع المُنفَّذة هنا بالتسلسل:

  المرحلة 1 — البصمة الإكلينيكية (Clinical Fingerprint):
      تلخيص بنيوي لحالة المريض من `schemas.ClinicalCase`، توليد أعلام فجوات
      الرعاية (CareGapFlag) آلياً من اكتمال البيانات، تمرير النتائج العرضية،
      وتنبيه فحص تفريقي (Differential Screening Alert) **دون أي جزم تشخيصي** —
      فقط قائمة اعتبارات يجب استبعادها إكلينيكياً من قبل الطبيب المعالج.

  المرحلة 2 — الاسترجاع البحثي الموجّه (Directed Retrieval):
      بناء استعلامات منظمة من البصمة الإكلينيكية (دون أي بيانات تعريفية)
      وتمريرها إلى `knowledge_engine.retrieve_evidence`، بالإضافة إلى مطابقة
      بنود المعايير المرجعية (McDonald/AAN/ECTRIMS-EAN) ذات الصلة بسياق الحالة.

  المرحلة 3 — مصفوفة مقارنة الخيارات العلاجية والسلامة والمراقبة:
      عرض معلوماتي بحت لفئات العلاجات المعدِّلة لسير المرض (DMT classes) مع
      اعتبارات السلامة المرتبطة بمؤشرات الحالة (JCV / AQP4 / MOG / الحمل /
      الموانع الموثّقة)، **دون ترتيب أو تفضيل أو توصية** باختيار علاج معيّن.

  المرحلة 4 — التوليف الأكاديمي وفصل مستويات الأدلة:
      دمج نتائج المرحلتين 2 و3 في تقرير واحد مع تصنيف صريح لمستوى كل دليل
      (توصية مرجعية / تجربة سريرية مسجّلة / أدب علمي منشور / لا يوجد دليل)،
      وتأكيد غير قابل للحذف بأن هذا التقرير إعلامي وليس قراراً سريرياً نهائياً.

لا تتضمن أي دالة في هذا الملف قراراً تشخيصياً أو علاجياً نهائياً. القرار النهائي
يبقى بيد الطبيب المعالج حصراً في جميع الحالات.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from schemas import (
    CareGapFlag,
    ClinicalCase,
    DiseaseActivityStatus,
    DiseaseCourse,
    DMTClass,
    IncidentalFinding,
    JCVAntibodyStatus,
    OCBStatus,
    PregnancyStatus,
)
from knowledge_engine import (
    DEFAULT_CONFIG,
    APIConfig,
    AggregatedEvidence,
    EvidenceItem,
    EvidenceSource,
    GuidelineCriterion,
    GuidelineFamily,
    IdentifierType,
    StructuredQuery,
    assert_no_fabricated_identifiers,
    get_guideline_criteria,
    retrieve_evidence,
)

logger = logging.getLogger("ms_platform.pipeline")

# ثابت ثابت المحتوى — لا يجوز لأي دالة في هذا الملف تعديله أو حذفه
PHYSICIAN_AUTHORITY_DISCLAIMER = (
    "هذا التقرير أداة دعم معلوماتي وتوليف أدلة فقط، وليس تشخيصاً أو قراراً علاجياً "
    "نهائياً. جميع الاستنتاجات التشخيصية والعلاجية تقع حصراً ضمن مسؤولية الطبيب "
    "المعالج المباشر للحالة، استناداً إلى تقييمه السريري الشامل للمريض."
)


# ============================================================================
# المرحلة 1: البصمة الإكلينيكية (Clinical Fingerprint)
# ============================================================================

class DifferentialScreeningAlert(BaseModel):
    """تنبيه فحص تفريقي — اعتبار يستحق الاستبعاد الإكلينيكي، وليس تشخيصاً بديلاً
    مطروحاً أو مرجَّحاً. الصياغة تتعمّد تجنّب أي فعل جازم (مثل 'يُعاني من')."""
    consideration: str = Field(..., min_length=1, max_length=300)
    triggered_by: str = Field(..., description="المعطى أو غياب المعطى الذي أثار هذا الاعتبار")
    is_diagnostic_assertion: bool = Field(
        default=False, frozen=True,
        description="ثابت دوماً False؛ موجود كعلامة بنيوية صريحة تمنع أي استهلاك "
                    "لاحق لهذا الحقل كتشخيص."
    )


class ClinicalFingerprint(BaseModel):
    """ملخص بنيوي للحالة + أعلام فجوات رعاية مولَّدة آلياً + تنبيهات فحص تفريقي."""
    case_id: str
    disease_course_summary: str
    activity_summary: str
    edss_summary: Optional[str] = None
    data_completeness_percent: float
    auto_generated_care_gaps: List[CareGapFlag] = Field(default_factory=list)
    carried_incidental_findings: List[IncidentalFinding] = Field(default_factory=list)
    differential_screening_alerts: List[DifferentialScreeningAlert] = Field(default_factory=list)
    documented_dmt_drug_terms: List[str] = Field(
        default_factory=list,
        description="أسماء/فئات الأدوية الموثّقة في التاريخ العلاجي، لتغذية استعلامات المرحلة 2."
    )


def _generate_care_gaps(case: ClinicalCase) -> List[CareGapFlag]:
    """يولّد أعلام فجوات رعاية بناءً على اكتمال البيانات الفعلي فقط — منطق
    شرطي صريح، بلا أي استدلال احتمالي أو تخمين لحالة المريض."""
    gaps: List[CareGapFlag] = []

    if case.labs_biomarkers.ocb_status == OCBStatus.NOT_TESTED:
        gaps.append(CareGapFlag(
            domain="labs",
            description="لم يُوثَّق فحص الأضداد قليلة النسيلة (OCB) في السائل الدماغي الشوكي.",
            suggested_action="قد يُستكمل فحص OCB إن كان مفيداً لدعم معايير التشخيص الحالية.",
        ))

    if (
        case.labs_biomarkers.jcv_antibody_status == JCVAntibodyStatus.NOT_TESTED
        and any(
            d.drug_class in (DMTClass.NATALIZUMAB,)
            for d in case.treatment_history.dmt_history
        )
    ):
        gaps.append(CareGapFlag(
            domain="labs",
            description="تاريخ علاجي يتضمن natalizumab دون توثيق حالة أضداد JCV.",
            suggested_action="يُنصح عادة بمراقبة دورية لحالة ومؤشر أضداد JCV ضمن بروتوكولات سلامة هذا الدواء.",
        ))

    if not case.mri.studies:
        gaps.append(CareGapFlag(
            domain="mri",
            description="لا توجد أي دراسة MRI موثّقة في الحالة.",
            suggested_action="تصوير أساسي للدماغ (و/أو النخاع الشوكي) ضروري عادة لتقييم عبء الآفات ومعايير التوزّع.",
        ))
    else:
        last_study = case.mri.studies[-1]
        if last_study.comparison_to_prior_available is None or last_study.comparison_to_prior_available is False:
            gaps.append(CareGapFlag(
                domain="mri",
                description="لا توجد دراسة MRI سابقة للمقارنة مع آخر تصوير موثّق.",
                suggested_action="مقارنة بدراسة أساس سابقة عادة ما تكون ضرورية لتقييم توزّع الزمن (DIT) ونشاط المرض.",
            ))
        if last_study.spinal_cord_performed is None:
            gaps.append(CareGapFlag(
                domain="mri",
                description="لم يُوثَّق ما إذا أُجري تصوير للنخاع الشوكي.",
                suggested_action=None,
            ))

    if case.disease_course.current_edss is None:
        gaps.append(CareGapFlag(
            domain="disease_course",
            description="لا توجد قيمة EDSS موثّقة لتتبّع الحالة الوظيفية.",
            suggested_action="تقييم EDSS موحّد مفيد عادة للمقارنة الطولية.",
        ))

    if case.treatment_history.pregnancy_status == PregnancyStatus.UNKNOWN:
        gaps.append(CareGapFlag(
            domain="treatment",
            description="حالة الحمل/التخطيط للحمل غير موثّقة.",
            suggested_action="توثيق هذا المعطى مهم عادة لتقييم سلامة أي علاج حالي أو مستقبلي.",
        ))

    return gaps


def _generate_differential_alerts(case: ClinicalCase) -> List[DifferentialScreeningAlert]:
    """
    تنبيهات فحص تفريقي صريحة الصياغة كـ'اعتبارات للاستبعاد' فقط، مبنية على
    معطيات موضوعية موثّقة أو غائبة — وليست محاولة لتشخيص بديل. لا تُستخدم أي
    صياغة من نوع 'الحالة الأرجح' أو 'يُحتمل تشخيصها بـ'.
    """
    alerts: List[DifferentialScreeningAlert] = []

    aqp4 = case.labs_biomarkers.anti_aqp4_status
    if aqp4 in (None, "not_tested"):
        alerts.append(DifferentialScreeningAlert(
            consideration=(
                "استبعاد اضطراب طيف التهاب العصب البصري والنخاع (NMOSD) عبر فحص "
                "أضداد AQP4 قبل التعويل الكامل على مسار MS، خصوصاً مع إصابة نخاعية "
                "أو بصرية بارزة."
            ),
            triggered_by="anti_aqp4_status غير موثّق (not_tested أو غائب)",
        ))
    elif aqp4 == "positive":
        alerts.append(DifferentialScreeningAlert(
            consideration=(
                "نتيجة AQP4 إيجابية موثّقة تستدعي مراجعة تشخيصية متخصصة لاستبعاد/"
                "تأكيد NMOSD بدل افتراض استمرار مسار MS تلقائياً."
            ),
            triggered_by="anti_aqp4_status = positive",
        ))

    mog = case.labs_biomarkers.anti_mog_status
    if mog == "positive":
        alerts.append(DifferentialScreeningAlert(
            consideration=(
                "نتيجة MOG إيجابية موثّقة تستدعي مراجعة تشخيصية متخصصة لاستبعاد/"
                "تأكيد MOGAD، لاختلاف المسار العلاجي والإنذاري عن MS النموذجي."
            ),
            triggered_by="anti_mog_status = positive",
        ))

    if case.labs_biomarkers.vitamin_d_ng_ml is not None and case.labs_biomarkers.vitamin_d_ng_ml < 20:
        alerts.append(DifferentialScreeningAlert(
            consideration=(
                "مستوى فيتامين D منخفض موثّق؛ يُؤخذ بالاعتبار كعامل مساهم محتمل في "
                "بعض الأعراض (مثل التعب) دون اعتباره تفسيراً كاملاً بديلاً لنشاط المرض."
            ),
            triggered_by=f"vitamin_d_ng_ml = {case.labs_biomarkers.vitamin_d_ng_ml}",
        ))

    if case.disease_course.disease_course == DiseaseCourse.RIS:
        alerts.append(DifferentialScreeningAlert(
            consideration=(
                "موجودات تصويرية فقط دون عرض إكلينيكي مطابق (RIS) — يُستبعد اعتبارها "
                "تشخيص MS إكلينيكي مؤكد قبل تقييم شامل حسب معايير McDonald 2017."
            ),
            triggered_by="disease_course = RIS",
        ))

    if not case.mri.studies and not case.symptoms.symptoms:
        alerts.append(DifferentialScreeningAlert(
            consideration=(
                "غياب كل من بيانات MRI والأعراض الموثّقة يجعل أي تصنيف لمسار المرض "
                "غير قابل للتأكيد حالياً، بصرف النظر عن القيمة المُدخلة لـ disease_course."
            ),
            triggered_by="لا توجد دراسات MRI ولا أعراض موثّقة",
        ))

    return alerts


def _extract_dmt_search_terms(case: ClinicalCase) -> List[str]:
    """يستخرج مصطلحات بحث عامة لأسماء/فئات الأدوية من التاريخ العلاجي، لاستخدامها
    في بناء استعلامات المرحلة 2 — نص عام للفئة الدوائية وليس بيانات مريض."""
    terms: List[str] = []
    class_to_term = {
        DMTClass.INTERFERON_BETA: "interferon beta",
        DMTClass.GLATIRAMER_ACETATE: "glatiramer acetate",
        DMTClass.TERIFLUNOMIDE: "teriflunomide",
        DMTClass.DIMETHYL_FUMARATE: "dimethyl fumarate",
        DMTClass.FUMARATE_OTHER: "fumarate",
        DMTClass.SPHINGOSINE_1P_MODULATOR: "sphingosine 1-phosphate modulator",
        DMTClass.NATALIZUMAB: "natalizumab",
        DMTClass.ANTI_CD20: "anti-CD20 monoclonal antibody",
        DMTClass.CLADRIBINE: "cladribine",
        DMTClass.ALEMTUZUMAB: "alemtuzumab",
        DMTClass.MITOXANTRONE: "mitoxantrone",
    }
    seen = set()
    for entry in case.treatment_history.dmt_history:
        term = class_to_term.get(entry.drug_class)
        if term and term not in seen:
            terms.append(term)
            seen.add(term)
    return terms


def stage1_clinical_fingerprint(case: ClinicalCase) -> ClinicalFingerprint:
    """المرحلة 1: بناء البصمة الإكلينيكية الكاملة من الحالة المُدخلة."""
    completeness = case.compute_basic_completeness()

    disease_course_summary = (
        f"{case.disease_course.disease_course.value} / "
        f"نشاط: {case.disease_course.activity_status.value} / "
        f"تقدّم: {case.disease_course.progression_status.value}"
    )
    activity_summary = (
        f"عدد النوبات الموثّقة: {len(case.disease_course.relapse_history)}؛ "
        f"معدل الانتكاس السنوي: "
        f"{case.disease_course.annualized_relapse_rate if case.disease_course.annualized_relapse_rate is not None else 'غير محسوب'}"
    )
    edss_summary = (
        f"EDSS الحالي: {case.disease_course.current_edss}"
        if case.disease_course.current_edss is not None else None
    )

    return ClinicalFingerprint(
        case_id=case.case_id,
        disease_course_summary=disease_course_summary,
        activity_summary=activity_summary,
        edss_summary=edss_summary,
        data_completeness_percent=completeness,
        auto_generated_care_gaps=_generate_care_gaps(case) + list(case.care_gaps),
        carried_incidental_findings=list(case.incidental_findings),
        differential_screening_alerts=_generate_differential_alerts(case),
        documented_dmt_drug_terms=_extract_dmt_search_terms(case),
    )


# ============================================================================
# المرحلة 2: الاسترجاع البحثي الموجّه (Directed Retrieval)
# ============================================================================

class GuidelineMatch(BaseModel):
    criterion: GuidelineCriterion
    match_reason: str


class RetrievalStageResult(BaseModel):
    queries_executed: List[StructuredQuery]
    aggregated_results: List[AggregatedEvidence]
    matched_guideline_criteria: List[GuidelineMatch]
    any_source_failure: bool


def _build_queries(fingerprint: ClinicalFingerprint, case: ClinicalCase) -> List[StructuredQuery]:
    """يبني استعلامات منظمة متعددة الزوايا من البصمة الإكلينيكية. لا يُدرج أي
    معرّف حالة أو بيانات تعريفية داخل نص الاستعلام — فقط مفاهيم إكلينيكية عامة."""
    queries: List[StructuredQuery] = [
        StructuredQuery(
            condition="multiple sclerosis",
            free_text_terms=[case.disease_course.disease_course.value.replace("_", " ")],
            max_results_per_source=8,
        )
    ]
    for drug_term in fingerprint.documented_dmt_drug_terms:
        queries.append(
            StructuredQuery(
                condition="multiple sclerosis",
                drug_term=drug_term,
                max_results_per_source=8,
            )
        )
    if case.treatment_history.pregnancy_status in (
        PregnancyStatus.PREGNANT, PregnancyStatus.PLANNING_PREGNANCY
    ):
        queries.append(
            StructuredQuery(
                condition="multiple sclerosis",
                free_text_terms=["pregnancy", "disease modifying therapy safety"],
                max_results_per_source=8,
            )
        )
    return queries


def _match_guideline_criteria(case: ClinicalCase, fingerprint: ClinicalFingerprint) -> List[GuidelineMatch]:
    matches: List[GuidelineMatch] = []

    if case.mri.dissemination_in_space_flag is not None or case.mri.dissemination_in_time_flag is not None:
        for crit in get_guideline_criteria(family=GuidelineFamily.MCDONALD_2017):
            if crit.category in ("dissemination_in_space", "dissemination_in_time", "csf_substitution"):
                matches.append(GuidelineMatch(
                    criterion=crit,
                    match_reason="توجد أعلام DIS/DIT مُدخلة في بيانات MRI للحالة.",
                ))

    if case.disease_course.disease_course == DiseaseCourse.RIS:
        for crit in get_guideline_criteria(family=GuidelineFamily.MCDONALD_2017, category="radiologically_isolated_syndrome"):
            matches.append(GuidelineMatch(criterion=crit, match_reason="مسار المرض المُدخل هو RIS."))

    if case.disease_course.activity_status == DiseaseActivityStatus.ACTIVE:
        for crit in get_guideline_criteria(family=GuidelineFamily.AAN, category="dmt_initiation"):
            matches.append(GuidelineMatch(criterion=crit, match_reason="حالة نشاط المرض موثّقة كـ 'نشط'."))
        for crit in get_guideline_criteria(family=GuidelineFamily.ECTRIMS_EAN, category="treatment_strategy"):
            matches.append(GuidelineMatch(criterion=crit, match_reason="حالة نشاط المرض موثّقة كـ 'نشط'."))

    if any(d.drug_class == DMTClass.NATALIZUMAB for d in case.treatment_history.dmt_history):
        for crit in get_guideline_criteria(family=GuidelineFamily.AAN, category="safety_monitoring"):
            matches.append(GuidelineMatch(criterion=crit, match_reason="تاريخ علاجي يتضمن natalizumab."))

    if case.labs_biomarkers.nfl_results:
        for crit in get_guideline_criteria(family=GuidelineFamily.ECTRIMS_EAN, category="biomarker_monitoring"):
            matches.append(GuidelineMatch(criterion=crit, match_reason="توجد نتائج NfL موثّقة للحالة."))

    if case.treatment_history.pregnancy_status in (
        PregnancyStatus.PREGNANT, PregnancyStatus.PLANNING_PREGNANCY
    ):
        for crit in get_guideline_criteria(family=GuidelineFamily.ECTRIMS_EAN, category="special_population"):
            matches.append(GuidelineMatch(criterion=crit, match_reason="حالة حمل/تخطيط حمل موثّقة."))

    if case.disease_course.relapse_history or case.disease_course.current_edss is not None:
        for crit in get_guideline_criteria(family=GuidelineFamily.AAN, category="monitoring_and_switching"):
            matches.append(GuidelineMatch(criterion=crit, match_reason="توجد بيانات نوبات أو EDSS تسمح بتقييم المراقبة/التبديل."))

    return matches


async def stage2_directed_retrieval(
    case: ClinicalCase,
    fingerprint: ClinicalFingerprint,
    config: APIConfig = DEFAULT_CONFIG,
) -> RetrievalStageResult:
    """المرحلة 2: تنفيذ الاستعلامات الموجّهة ومطابقة المعايير المرجعية."""
    queries = _build_queries(fingerprint, case)
    aggregated_results: List[AggregatedEvidence] = []
    any_failure = False

    for query in queries:
        result = await retrieve_evidence(query, config)
        assert_no_fabricated_identifiers(result.all_items)
        aggregated_results.append(result)
        if result.partial_failure or result.all_sources_failed:
            any_failure = True

    matched_criteria = _match_guideline_criteria(case, fingerprint)

    return RetrievalStageResult(
        queries_executed=queries,
        aggregated_results=aggregated_results,
        matched_guideline_criteria=matched_criteria,
        any_source_failure=any_failure,
    )


# ============================================================================
# المرحلة 3: مصفوفة مقارنة الخيارات العلاجية والسلامة والمراقبة
# ============================================================================

class TreatmentOptionRow(BaseModel):
    """صف معلوماتي واحد في مصفوفة المقارنة — عرض محايد لفئة علاجية واحدة، دون
    أي ترتيب أفضلية أو توصية باختيارها أو استبعادها نهائياً."""
    drug_class: DMTClass
    general_safety_considerations: List[str] = Field(default_factory=list)
    monitoring_considerations: List[str] = Field(default_factory=list)
    flagged_relevant_to_this_case: List[str] = Field(
        default_factory=list,
        description="أسباب موضوعية لماذا تظهر هذه الفئة كمعلومة ذات صلة بمعطيات هذه الحالة تحديداً."
    )
    documented_contraindication_in_case: bool = Field(
        default=False,
        description="True إذا كانت هذه الفئة مذكورة صراحة ضمن moموانع موثّقة في ملف الحالة."
    )


class TreatmentOptionsMatrix(BaseModel):
    rows: List[TreatmentOptionRow]
    note: str = Field(
        default=(
            "هذه المصفوفة عرض معلوماتي مقارن لاعتبارات السلامة والمراقبة العامة لكل "
            "فئة علاجية، وليست تصنيفاً بالأفضلية ولا توصية باختيار علاج معيّن. اختيار "
            "العلاج يعتمد على تقييم شامل من الطبيب المعالج."
        ),
        frozen=True,
    )


# قاعدة معرفة ثابتة لاعتبارات السلامة/المراقبة العامة لكل فئة (معلومات عامة
# متداولة أكاديمياً وليست مأخوذة حرفياً من نشرة منتج معينة؛ تُستخدم هنا كعرض
# تعليمي مقارن عام فقط، وتبقى مرجعيات الأدلة الفعلية في المرحلة 2/4).
_DMT_SAFETY_KNOWLEDGE: Dict[DMTClass, Tuple[List[str], List[str]]] = {
    DMTClass.INTERFERON_BETA: (
        ["أعراض شبيهة بالإنفلونزا شائعة عند البدء", "تفاعلات موضع الحقن"],
        ["وظائف الكبد الدورية", "تعداد الدم الكامل الدوري"],
    ),
    DMTClass.GLATIRAMER_ACETATE: (
        ["تفاعلات موضع الحقن", "نادراً: تفاعل جهازي عابر بعد الحقن"],
        ["متابعة سريرية دورية روتينية دون مراقبة مخبرية مكثفة عادة"],
    ),
    DMTClass.TERIFLUNOMIDE: (
        ["سمية كبدية محتملة", "مُستحسَن تجنّبه أثناء الحمل مع ضرورة بروتوكول غسيل دوائي عند التخطيط للحمل"],
        ["وظائف الكبد الدورية", "ضغط الدم", "تعداد الدم الكامل الدوري"],
    ),
    DMTClass.DIMETHYL_FUMARATE: (
        ["احمرار الجلد (flushing)", "أعراض هضمية", "نقص لمفاويات محتمل"],
        ["تعداد اللمفاويات الدوري", "وظائف الكبد الدورية"],
    ),
    DMTClass.FUMARATE_OTHER: (
        ["أعراض هضمية", "نقص لمفاويات محتمل"],
        ["تعداد اللمفاويات الدوري"],
    ),
    DMTClass.SPHINGOSINE_1P_MODULATOR: (
        ["بطء قلب عابر عند الجرعة الأولى في بعض الجزيئات", "خطر وذمة بقعية"],
        ["تخطيط كهربية القلب عند البدء لبعض الجزيئات", "فحص عين أساسي ودوري", "تعداد اللمفاويات"],
    ),
    DMTClass.NATALIZUMAB: (
        ["خطر اعتلال بيضاء الدماغ متعدد البؤر التقدمي (PML) المرتبط بحالة أضداد JCV ومدة العلاج"],
        ["حالة ومؤشر أضداد JCV الدوري", "تقييم عصبي دوري لمراقبة أعراض PML المحتملة"],
    ),
    DMTClass.ANTI_CD20: (
        ["نقص غلوبولين مناعي محتمل مع الاستخدام طويل الأمد", "خطر عدوى", "تفاعلات التسريب"],
        ["مستويات الغلوبولين المناعي الدورية", "فحص قبل التطعيمات الحية الموهّنة"],
    ),
    DMTClass.CLADRIBINE: (
        ["نقص لمفاويات كبير مؤقت", "موانع نسبية في بعض حالات العدوى النشطة"],
        ["تعداد اللمفاويات قبل كل دورة علاجية", "فحص فيروسات الكبد الأساسي"],
    ),
    DMTClass.ALEMTUZUMAB: (
        ["خطر اضطرابات مناعية ذاتية ثانوية (مثل الغدة الدرقية)", "تفاعلات التسريب"],
        ["مراقبة وظائف الغدة الدرقية الدورية لسنوات بعد آخر جرعة", "تعداد الدم الدوري"],
    ),
    DMTClass.MITOXANTRONE: (
        ["سمية قلبية تراكمية محتملة", "خطر لوكيميا ثانوية نادر"],
        ["تقييم الكسر القذفي للقلب الدوري", "تعداد الدم الدوري"],
    ),
}


def stage3_treatment_options_matrix(case: ClinicalCase) -> TreatmentOptionsMatrix:
    """
    المرحلة 3: بناء مصفوفة معلوماتية لاعتبارات السلامة/المراقبة لكل فئة علاجية
    معروفة، مع تمييز الفئات التي تظهر موانع موثّقة صراحة في ملف الحالة. لا
    تُرتَّب الصفوف بأي شكل يوحي بالأفضلية (ترتيب أبجدي/تصنيفي ثابت فقط).
    """
    documented_contraindicated_classes = {
        c for contraindication in case.treatment_history.contraindications
        for c in contraindication.relevant_drug_classes
    }
    current_or_past_classes = {d.drug_class for d in case.treatment_history.dmt_history}

    rows: List[TreatmentOptionRow] = []
    for drug_class, (safety, monitoring) in _DMT_SAFETY_KNOWLEDGE.items():
        flagged_reasons: List[str] = []

        if drug_class == DMTClass.NATALIZUMAB and case.labs_biomarkers.jcv_antibody_status == JCVAntibodyStatus.POSITIVE:
            flagged_reasons.append("حالة أضداد JCV إيجابية موثّقة في الحالة — ذات صلة مباشرة باعتبارات سلامة هذه الفئة.")

        if drug_class == DMTClass.TERIFLUNOMIDE and case.treatment_history.pregnancy_status in (
            PregnancyStatus.PREGNANT, PregnancyStatus.PLANNING_PREGNANCY
        ):
            flagged_reasons.append("حالة حمل/تخطيط حمل موثّقة — ذات صلة مباشرة باعتبارات سلامة هذه الفئة.")

        if drug_class in current_or_past_classes:
            flagged_reasons.append("هذه الفئة موجودة ضمن التاريخ العلاجي الموثّق لهذه الحالة (حالياً أو سابقاً).")

        rows.append(TreatmentOptionRow(
            drug_class=drug_class,
            general_safety_considerations=safety,
            monitoring_considerations=monitoring,
            flagged_relevant_to_this_case=flagged_reasons,
            documented_contraindication_in_case=drug_class in documented_contraindicated_classes,
        ))

    return TreatmentOptionsMatrix(rows=rows)


# ============================================================================
# المرحلة 4: التوليف الأكاديمي وفصل مستويات الأدلة
# ============================================================================

class EvidenceLevel(str, Enum):
    GUIDELINE_RECOMMENDATION = "guideline_recommendation"
    CLINICAL_TRIAL_REGISTRY = "clinical_trial_registry"
    PEER_REVIEWED_LITERATURE = "peer_reviewed_literature"
    NONE_FOUND = "none_found"


class LeveledEvidenceGroup(BaseModel):
    level: EvidenceLevel
    level_caveat: str
    guideline_items: List[GuidelineMatch] = Field(default_factory=list)
    literature_items: List[EvidenceItem] = Field(default_factory=list)


_LEVEL_CAVEATS: Dict[EvidenceLevel, str] = {
    EvidenceLevel.GUIDELINE_RECOMMENDATION: (
        "بنود مرجعية مُصاغة بلغة الكاتب من مرجعيات راسخة؛ تتطلب تحقق يدوي من النص "
        "الأصلي المنشور قبل أي استخدام توثيقي رسمي (citation غير مُعبَّأ تلقائياً)."
    ),
    EvidenceLevel.CLINICAL_TRIAL_REGISTRY: (
        "سجلات تجارب سريرية من ClinicalTrials.gov؛ التسجيل لا يعني بالضرورة نتائج "
        "إيجابية أو اكتمال التجربة — يُراجع حالة التجنيد والمرحلة قبل الاستشهاد بها كدليل نتائج."
    ),
    EvidenceLevel.PEER_REVIEWED_LITERATURE: (
        "عناصر من PubMed/Europe PMC/OpenAlex دون تقييم تصميم الدراسة أو جودتها المنهجية "
        "آلياً؛ تتطلب تقييماً نقدياً من الطبيب المعالج أو مختص قبل الاعتماد عليها إكلينيكياً."
    ),
    EvidenceLevel.NONE_FOUND: (
        "لم يُعثر على دليل مطابق لهذا المحور ضمن المصادر المُستعلَمة في هذه الجلسة؛ "
        "هذا لا يعني غياب الأدلة في الأدب الطبي عموماً، بل غياب نتيجة مطابقة في هذا الاسترجاع تحديداً."
    ),
}


class ClinicalSynthesisReport(BaseModel):
    """التقرير النهائي الموحّد — مُخرَج خط الأنابيب الكامل لحالة واحدة."""
    case_id: str
    generated_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    fingerprint: ClinicalFingerprint
    retrieval_had_source_failures: bool
    leveled_evidence: List[LeveledEvidenceGroup]
    treatment_options_matrix: TreatmentOptionsMatrix
    physician_authority_disclaimer: str = Field(
        default=PHYSICIAN_AUTHORITY_DISCLAIMER, frozen=True
    )


def _dedupe_across_queries(items: List[EvidenceItem]) -> List[EvidenceItem]:
    """
    إزالة تكرار عناصر الأدلة عبر استعلامات متعددة للمرحلة 2 (كل استعلام يُزيل
    تكراره داخلياً في knowledge_engine، لكن نفس العنصر قد يظهر مجدداً عبر
    استعلام مختلف — مثال: نفس التجربة السريرية تظهر في استعلام الدواء X
    واستعلام المرض العام معاً). العناصر بلا معرّف صريح تُبقى كما هي لغياب
    أساس آمن للمطابقة بينها.
    """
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


def stage4_academic_synthesis(
    fingerprint: ClinicalFingerprint,
    retrieval: RetrievalStageResult,
    treatment_matrix: TreatmentOptionsMatrix,
) -> ClinicalSynthesisReport:
    """المرحلة 4: دمج مخرجات المرحلتين 2 و3 وتصنيفها بمستويات أدلة صريحة."""
    all_literature_items: List[EvidenceItem] = []
    trial_items: List[EvidenceItem] = []
    for agg in retrieval.aggregated_results:
        for item in agg.all_items:
            if item.source == EvidenceSource.CLINICALTRIALS_GOV:
                trial_items.append(item)
            else:
                all_literature_items.append(item)

    all_literature_items = _dedupe_across_queries(all_literature_items)
    trial_items = _dedupe_across_queries(trial_items)

    groups: List[LeveledEvidenceGroup] = []

    groups.append(LeveledEvidenceGroup(
        level=EvidenceLevel.GUIDELINE_RECOMMENDATION,
        level_caveat=_LEVEL_CAVEATS[EvidenceLevel.GUIDELINE_RECOMMENDATION],
        guideline_items=retrieval.matched_guideline_criteria,
    ))

    groups.append(LeveledEvidenceGroup(
        level=EvidenceLevel.CLINICAL_TRIAL_REGISTRY,
        level_caveat=_LEVEL_CAVEATS[EvidenceLevel.CLINICAL_TRIAL_REGISTRY],
        literature_items=trial_items,
    ))

    groups.append(LeveledEvidenceGroup(
        level=EvidenceLevel.PEER_REVIEWED_LITERATURE,
        level_caveat=_LEVEL_CAVEATS[EvidenceLevel.PEER_REVIEWED_LITERATURE],
        literature_items=all_literature_items,
    ))

    if not retrieval.matched_guideline_criteria and not trial_items and not all_literature_items:
        groups.append(LeveledEvidenceGroup(
            level=EvidenceLevel.NONE_FOUND,
            level_caveat=_LEVEL_CAVEATS[EvidenceLevel.NONE_FOUND],
        ))

    return ClinicalSynthesisReport(
        case_id=fingerprint.case_id,
        fingerprint=fingerprint,
        retrieval_had_source_failures=retrieval.any_source_failure,
        leveled_evidence=groups,
        treatment_options_matrix=treatment_matrix,
    )


# ============================================================================
# نقطة الدخول الموحّدة لخط الأنابيب الكامل
# ============================================================================

async def run_full_pipeline(
    case: ClinicalCase,
    config: APIConfig = DEFAULT_CONFIG,
) -> ClinicalSynthesisReport:
    """ينفّذ المراحل الأربع بالتسلسل على حالة واحدة ويُعيد التقرير الموحّد."""
    logger.info("بدء خط الأنابيب للحالة: %s", case.case_id)

    fingerprint = stage1_clinical_fingerprint(case)
    logger.info("اكتملت المرحلة 1 — اكتمال البيانات: %s%%", fingerprint.data_completeness_percent)

    retrieval = await stage2_directed_retrieval(case, fingerprint, config)
    logger.info(
        "اكتملت المرحلة 2 — عدد الاستعلامات: %d، فشل مصدر واحد على الأقل: %s",
        len(retrieval.queries_executed), retrieval.any_source_failure,
    )

    treatment_matrix = stage3_treatment_options_matrix(case)
    logger.info("اكتملت المرحلة 3 — عدد فئات العلاج المعروضة: %d", len(treatment_matrix.rows))

    report = stage4_academic_synthesis(fingerprint, retrieval, treatment_matrix)
    logger.info("اكتملت المرحلة 4 — التقرير جاهز للحالة: %s", report.case_id)

    return report


__all__ = [
    "PHYSICIAN_AUTHORITY_DISCLAIMER",
    "DifferentialScreeningAlert",
    "ClinicalFingerprint",
    "GuidelineMatch",
    "RetrievalStageResult",
    "TreatmentOptionRow",
    "TreatmentOptionsMatrix",
    "EvidenceLevel",
    "LeveledEvidenceGroup",
    "ClinicalSynthesisReport",
    "stage1_clinical_fingerprint",
    "stage2_directed_retrieval",
    "stage3_treatment_options_matrix",
    "stage4_academic_synthesis",
    "run_full_pipeline",
]
