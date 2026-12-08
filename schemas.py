"""
schemas.py
==========
Milestone 1 — Clinical Case Data Schema
Multiple Sclerosis (MS) Clinical Decision-Support & Evidence-Synthesis Platform

يوفر هذا الملف نموذج بيانات منظم بالكامل (Pydantic v2) لتمثيل حالة سريرية واحدة
عبر خمسة محاور إكلينيكية، مع الالتزام الصارم بالضوابط التالية:

  1) إخفاء الهوية التام: لا يوجد أي حقل اسم/تاريخ ميلاد/رقم هوية/عنوان. يُستخدم
     `case_id` فقط كمعرّف غير قابل لإعادة التعريف (pseudonymous).
  2) دعم `None` (قيمة فارغة) صراحة في كل الحقول الحيوية/المخبرية التي قد لا تتوفر
     (مثل NfL وJCV والأضداد الموجّهة قليلة النسيلة OCBs)، دون افتراض قيم افتراضية
     قد تُفهم كمعطى سريري فعلي.
  3) فصل صارم بين: (أ) المعطيات المُدخلة الخام، (ب) مؤشرات/أعلام مشتقة آلياً
     لأغراض فحص الاكتمال وفجوات الرعاية، (ج) أي قرار علاجي — والذي لا يقع ضمن
     هذا المخطط إطلاقاً؛ القرار العلاجي النهائي من اختصاص الطبيب المعالج حصراً.
  4) لا تحتوي هذه الطبقة على أي استدلال تشخيصي أو علاجي؛ هي طبقة تمثيل بيانات
     (data representation layer) فقط، تُغذّي لاحقاً pipeline.py وknowledge_engine.py.

يلتزم هذا الملف بعدم ترك أي دالة فارغة أو placeholder؛ كل validator ومنطق تحقق
مكتوب وقابل للتنفيذ فعلياً.
"""

from __future__ import annotations

import re
from datetime import date
from enum import Enum
from typing import List, Optional

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

# ============================================================================
# ثوابت وأنماط التحقق (Validation Patterns)
# ============================================================================

# نمط Case ID: بادئة ثابتة + تجزئة/معرّف عشوائي، لا يحمل أي دلالة تعريفية شخصية.
# مثال صالح: MS-CASE-7F3A9B21  |  MS-CASE-0001A2
CASE_ID_PATTERN = re.compile(r"^MS-CASE-[A-Z0-9]{4,32}$")

SCHEMA_VERSION = "1.0.0"


# ============================================================================
# التعدادات المضبوطة (Controlled Vocabularies)
# ============================================================================

class DiseaseCourse(str, Enum):
    """مسارات المرض وفق تصنيف Lublin 2013 المُحدّث (ECTRIMS/AAN)."""
    CIS = "CIS"                        # Clinically Isolated Syndrome
    RIS = "RIS"                        # Radiologically Isolated Syndrome
    RRMS = "RRMS"                       # Relapsing-Remitting MS
    SPMS_ACTIVE = "SPMS_active"         # Secondary Progressive - with activity
    SPMS_NON_ACTIVE = "SPMS_non_active"
    PPMS_ACTIVE = "PPMS_active"         # Primary Progressive - with activity
    PPMS_NON_ACTIVE = "PPMS_non_active"
    UNKNOWN = "unknown"


class DiseaseActivityStatus(str, Enum):
    ACTIVE = "active"
    NOT_ACTIVE = "not_active"
    INDETERMINATE = "indeterminate"


class ProgressionStatus(str, Enum):
    WITH_PROGRESSION = "with_progression"
    WITHOUT_PROGRESSION = "without_progression"
    NOT_APPLICABLE = "not_applicable"


class FunctionalSystem(str, Enum):
    """الأنظمة الوظيفية حسب مقياس Kurtzke Functional Systems (FSS)."""
    PYRAMIDAL = "pyramidal"
    CEREBELLAR = "cerebellar"
    BRAINSTEM = "brainstem"
    SENSORY = "sensory"
    BOWEL_BLADDER = "bowel_bladder"
    VISUAL = "visual"
    CEREBRAL_MENTAL = "cerebral_mental"
    OTHER = "other"


class SymptomSeverity(str, Enum):
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"
    UNKNOWN = "unknown"


class LesionLocation(str, Enum):
    """مواقع الآفات وفق معايير McDonald 2017 لتوزّع المكان (DIS)."""
    PERIVENTRICULAR = "periventricular"
    CORTICAL_JUXTACORTICAL = "cortical_juxtacortical"
    INFRATENTORIAL = "infratentorial"
    SPINAL_CORD = "spinal_cord"
    OPTIC_NERVE = "optic_nerve"


class MRISequenceQuality(str, Enum):
    ADEQUATE = "adequate"
    SUBOPTIMAL = "suboptimal"
    NOT_PERFORMED = "not_performed"


class OCBStatus(str, Enum):
    """نتيجة الأضداد قليلة النسيلة (Oligoclonal Bands) في السائل الدماغي الشوكي."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NOT_TESTED = "not_tested"
    INDETERMINATE = "indeterminate"


class JCVAntibodyStatus(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NOT_TESTED = "not_tested"


class DMTClass(str, Enum):
    """تصنيف عام لفئات العلاجات المعدّلة لسير المرض (لا يمثل توصية علاجية)."""
    INTERFERON_BETA = "interferon_beta"
    GLATIRAMER_ACETATE = "glatiramer_acetate"
    TERIFLUNOMIDE = "teriflunomide"
    DIMETHYL_FUMARATE = "dimethyl_fumarate"
    FUMARATE_OTHER = "fumarate_other"
    SPHINGOSINE_1P_MODULATOR = "s1p_modulator"
    NATALIZUMAB = "natalizumab"
    ANTI_CD20 = "anti_cd20"
    CLADRIBINE = "cladribine"
    ALEMTUZUMAB = "alemtuzumab"
    MITOXANTRONE = "mitoxantrone"
    OTHER = "other"
    NONE = "none"


class DiscontinuationReason(str, Enum):
    LACK_OF_EFFICACY = "lack_of_efficacy"
    ADVERSE_EVENT = "adverse_event"
    SAFETY_CONCERN = "safety_concern"
    PATIENT_PREFERENCE = "patient_preference"
    PREGNANCY_PLANNING = "pregnancy_planning"
    ACCESS_COST = "access_cost"
    PHYSICIAN_DECISION = "physician_decision"
    OTHER = "other"
    NOT_APPLICABLE = "not_applicable"


class PregnancyStatus(str, Enum):
    NOT_PREGNANT = "not_pregnant"
    PREGNANT = "pregnant"
    PLANNING_PREGNANCY = "planning_pregnancy"
    BREASTFEEDING = "breastfeeding"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"


# ============================================================================
# المحور 1: مسار المرض (Disease Course)
# ============================================================================

class RelapseRecord(BaseModel):
    """سجل نوبة انتكاسية واحدة. لا تواريخ ميلادية مطلقة؛ تُستخدم مدد نسبية فقط
    لتفادي أي أثر زمني قد يُستخدم لإعادة التعريف الشخصي."""
    months_since_onset: Optional[float] = Field(
        default=None, ge=0,
        description="عدد الأشهر منذ بداية المرض وحتى هذه النوبة، إن توفر."
    )
    functional_systems_involved: List[FunctionalSystem] = Field(default_factory=list)
    residual_deficit: Optional[bool] = Field(
        default=None, description="هل تبقّى عجز وظيفي بعد التعافي من النوبة؟"
    )
    steroid_treated: Optional[bool] = None


class DiseaseCourseAxis(BaseModel):
    disease_course: DiseaseCourse = DiseaseCourse.UNKNOWN
    activity_status: DiseaseActivityStatus = DiseaseActivityStatus.INDETERMINATE
    progression_status: ProgressionStatus = ProgressionStatus.NOT_APPLICABLE
    disease_duration_months: Optional[float] = Field(
        default=None, ge=0,
        description="مدة المرض بالأشهر منذ أول عرض موثّق (موضوعياً أو إكلينيكياً)."
    )
    annualized_relapse_rate: Optional[float] = Field(
        default=None, ge=0,
        description="معدل الانتكاس السنوي المحسوب إن توفرت بيانات كافية؛ وإلا None."
    )
    relapse_history: List[RelapseRecord] = Field(default_factory=list)
    current_edss: Optional[float] = Field(
        default=None, ge=0.0, le=10.0,
        description="مقياس EDSS الحالي (0–10 بخطوات 0.5)."
    )
    edss_trend_12mo: Optional[str] = Field(
        default=None,
        description="وصف حر مختصر لاتجاه EDSS خلال آخر 12 شهراً إن وُجد توثيق (مثال: 'ثابت'، 'ارتفاع 1.0 نقطة')."
    )

    @field_validator("current_edss")
    @classmethod
    def _validate_edss_step(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        # EDSS يُسجَّل بخطوات 0.5 فقط
        if round(v * 2) / 2 != v:
            raise ValueError("قيمة EDSS يجب أن تكون بخطوات 0.5 (مثال: 3.0, 3.5, 4.0).")
        return v


# ============================================================================
# المحور 2: الأعراض (Symptoms)
# ============================================================================

class SymptomEntry(BaseModel):
    functional_system: FunctionalSystem
    description: str = Field(..., min_length=1, max_length=500)
    severity: SymptomSeverity = SymptomSeverity.UNKNOWN
    onset_months_ago: Optional[float] = Field(default=None, ge=0)
    is_current: bool = Field(
        default=True, description="هل العرض فعّال حالياً أم تاريخي/متحلّل؟"
    )
    fluctuates_with_heat_fatigue: Optional[bool] = Field(
        default=None, description="ظاهرة Uhthoff أو تفاقم بالحرارة/الإجهاد."
    )


class SymptomsAxis(BaseModel):
    symptoms: List[SymptomEntry] = Field(default_factory=list)
    fatigue_present: Optional[bool] = None
    cognitive_complaint_present: Optional[bool] = Field(
        default=None,
        description="شكوى معرفية ذاتية (دون جزم بوجود عجز معرفي موضوعي)."
    )
    paroxysmal_symptoms: List[str] = Field(
        default_factory=list,
        description="أعراض نوبية قصيرة (مثال: تشنج توني مؤلم، ألم العصب مثلث التوائم)."
    )


# ============================================================================
# المحور 3: التصوير بالرنين المغناطيسي (MRI)
# ============================================================================

class MRILesionFinding(BaseModel):
    location: LesionLocation
    lesion_count: Optional[int] = Field(default=None, ge=0)
    new_or_enlarging_t2: Optional[bool] = None
    gadolinium_enhancing: Optional[bool] = None


class MRIStudy(BaseModel):
    study_months_since_onset: Optional[float] = Field(default=None, ge=0)
    sequence_quality: MRISequenceQuality = MRISequenceQuality.ADEQUATE
    brain_performed: bool = True
    spinal_cord_performed: Optional[bool] = None
    lesion_findings: List[MRILesionFinding] = Field(default_factory=list)
    total_t2_lesion_burden: Optional[int] = Field(default=None, ge=0)
    gadolinium_enhancing_lesion_count: Optional[int] = Field(default=None, ge=0)
    brain_volume_loss_percent_annualized: Optional[float] = Field(
        default=None,
        description="نسبة فقد حجم الدماغ السنوية إن توفر قياس كمي موثوق (%)."
    )
    comparison_to_prior_available: Optional[bool] = Field(
        default=None, description="هل توفرت دراسة سابقة للمقارنة؟ ضروري لتقييم DIT."
    )


class MRIAxis(BaseModel):
    studies: List[MRIStudy] = Field(default_factory=list)
    dissemination_in_space_flag: Optional[bool] = Field(
        default=None,
        description="علم مشتق (derived flag) يشير إلى استيفاء معيار توزّع المكان "
                    "وفق McDonald 2017 بناءً على البيانات المُدخلة — وليس تشخيصاً نهائياً."
    )
    dissemination_in_time_flag: Optional[bool] = Field(
        default=None,
        description="علم مشتق لتوزّع الزمن (DIT)؛ يتطلب مقارنة زمنية أو تواجد آفة معزّزة وغير معزّزة معاً."
    )

    @model_validator(mode="after")
    def _flags_require_data(self) -> "MRIAxis":
        if (self.dissemination_in_space_flag is True) and not self.studies:
            raise ValueError(
                "لا يمكن تفعيل علم dissemination_in_space_flag دون أي دراسة MRI مُدخلة."
            )
        return self


# ============================================================================
# المحور 4: التحاليل والمؤشرات الحيوية (Labs & Biomarkers)
# ============================================================================

class NfLResult(BaseModel):
    """بروتين الخيوط العصبية الخفيفة (Neurofilament Light Chain)."""
    specimen: Optional[str] = Field(default=None, description="'serum' أو 'CSF'")
    value_pg_ml: Optional[float] = Field(default=None, ge=0)
    z_score_or_percentile: Optional[float] = Field(
        default=None,
        description="قيمة معيارية مصححة بالعمر/الـ BMI إن توفرت من المختبر المرجعي."
    )
    collection_months_since_onset: Optional[float] = Field(default=None, ge=0)


class LabsBiomarkersAxis(BaseModel):
    nfl_results: List[NfLResult] = Field(default_factory=list)
    ocb_status: OCBStatus = OCBStatus.NOT_TESTED
    csf_igg_index: Optional[float] = Field(default=None, ge=0)
    jcv_antibody_status: JCVAntibodyStatus = JCVAntibodyStatus.NOT_TESTED
    jcv_antibody_index: Optional[float] = Field(default=None, ge=0)
    anti_aqp4_status: Optional[str] = Field(
        default=None, description="'positive' / 'negative' / 'not_tested' — لنفي NMOSD."
    )
    anti_mog_status: Optional[str] = Field(
        default=None, description="'positive' / 'negative' / 'not_tested' — لنفي MOGAD."
    )
    vitamin_d_ng_ml: Optional[float] = Field(default=None, ge=0)
    baseline_cbc_normal: Optional[bool] = None
    baseline_lft_normal: Optional[bool] = None
    varicella_zoster_immune: Optional[bool] = Field(
        default=None, description="ذو صلة بسلامة بعض العلاجات (مثال: علاجات استنزاف الخلايا الليمفاوية)."
    )
    tb_screening_result: Optional[str] = Field(
        default=None, description="'negative' / 'positive' / 'not_tested' / 'indeterminate'."
    )

    @field_validator("anti_aqp4_status", "anti_mog_status", "tb_screening_result")
    @classmethod
    def _validate_status_strings(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        allowed = {"positive", "negative", "not_tested", "indeterminate"}
        if v not in allowed:
            raise ValueError(f"القيمة يجب أن تكون إحدى: {sorted(allowed)}")
        return v


# ============================================================================
# المحور 5: التاريخ العلاجي والموانع (Treatment History & Contraindications)
# ============================================================================

class DMTHistoryEntry(BaseModel):
    drug_class: DMTClass
    drug_name_generic: Optional[str] = Field(default=None, max_length=200)
    start_months_since_onset: Optional[float] = Field(default=None, ge=0)
    stop_months_since_onset: Optional[float] = Field(default=None, ge=0)
    is_current: bool = False
    discontinuation_reason: DiscontinuationReason = DiscontinuationReason.NOT_APPLICABLE
    adverse_events_noted: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent_timeline(self) -> "DMTHistoryEntry":
        if (
            self.start_months_since_onset is not None
            and self.stop_months_since_onset is not None
            and self.stop_months_since_onset < self.start_months_since_onset
        ):
            raise ValueError("تاريخ إيقاف العلاج لا يمكن أن يسبق تاريخ بدايته.")
        if self.is_current and self.stop_months_since_onset is not None:
            raise ValueError("علاج مُعلَّم كـ 'حالي' لا يجوز أن يملك تاريخ إيقاف.")
        return self


class Contraindication(BaseModel):
    description: str = Field(..., min_length=1, max_length=300)
    relevant_drug_classes: List[DMTClass] = Field(default_factory=list)
    severity: Optional[str] = Field(
        default=None, description="'absolute' أو 'relative'"
    )

    @field_validator("severity")
    @classmethod
    def _validate_severity(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if v not in {"absolute", "relative"}:
            raise ValueError("severity يجب أن تكون 'absolute' أو 'relative'.")
        return v


class TreatmentHistoryAxis(BaseModel):
    dmt_history: List[DMTHistoryEntry] = Field(default_factory=list)
    contraindications: List[Contraindication] = Field(default_factory=list)
    comorbidities: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    pregnancy_status: PregnancyStatus = PregnancyStatus.UNKNOWN
    concomitant_medications: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _single_current_dmt(self) -> "TreatmentHistoryAxis":
        current = [d for d in self.dmt_history if d.is_current]
        if len(current) > 1:
            raise ValueError(
                "لا يمكن وجود أكثر من علاج واحد مُعلَّم كـ 'حالي' (is_current=True) في آن واحد."
            )
        return self


# ============================================================================
# فجوات الرعاية والنتائج العرضية (Care Gaps & Incidental Findings)
# ============================================================================

class CareGapFlag(BaseModel):
    """علم مشتق آلياً يشير إلى نقص بيانات أو فحص موصى به لم يُوثَّق — وليس أمراً
    طبياً تنفيذياً. يُغذّي لاحقاً pipeline.py لعرضه على الطبيب المعالج فقط."""
    domain: str = Field(..., description="المحور المرتبط (مثال: 'labs', 'mri', 'treatment')")
    description: str = Field(..., min_length=1, max_length=300)
    suggested_action: Optional[str] = Field(
        default=None, max_length=300,
        description="اقتراح عام لما قد يُستكمل (دون أي صياغة أمر تنفيذي أو تشخيص)."
    )


class IncidentalFinding(BaseModel):
    domain: str = Field(..., description="مصدر الملاحظة (مثال: 'MRI', 'labs')")
    description: str = Field(..., min_length=1, max_length=500)
    requires_attention: Optional[bool] = Field(
        default=None,
        description="علم يُشير إلى أن الموجودة قد تستدعي تقييماً منفصلاً عن مسار MS."
    )


# ============================================================================
# النموذج الجذري (Root Clinical Case Model)
# ============================================================================

class CaseMetadata(BaseModel):
    schema_version: str = Field(default=SCHEMA_VERSION, frozen=True)
    record_created_relative_note: Optional[str] = Field(
        default=None,
        description="ملاحظة حرة غير مؤرَّخة تقويمياً (تفادياً لأي معلومة تعريفية "
                    "زمنية)، مثال: 'زيارة متابعة روتينية'."
    )
    data_completeness_percent: Optional[float] = Field(
        default=None, ge=0, le=100,
        description="نسبة اكتمال الحقول الأساسية، تُحسب آلياً في طبقة لاحقة (pipeline)."
    )


class ClinicalCase(BaseModel):
    """
    النموذج الجذري الذي يجمع المحاور الخمسة لحالة سريرية واحدة، مع فصل واضح بين
    البيانات الخام (raw inputs) والأعلام المشتقة (derived flags) الخاصة بفجوات
    الرعاية والنتائج العرضية. هذا النموذج لا يتضمن أي حقل تشخيص أو توصية علاجية.
    """

    case_id: str = Field(
        ...,
        description="معرّف الحالة المجهول الهوية بصيغة MS-CASE-XXXXXXXX فقط.",
    )

    disease_course: DiseaseCourseAxis = Field(default_factory=DiseaseCourseAxis)
    symptoms: SymptomsAxis = Field(default_factory=SymptomsAxis)
    mri: MRIAxis = Field(default_factory=MRIAxis)
    labs_biomarkers: LabsBiomarkersAxis = Field(default_factory=LabsBiomarkersAxis)
    treatment_history: TreatmentHistoryAxis = Field(default_factory=TreatmentHistoryAxis)

    care_gaps: List[CareGapFlag] = Field(default_factory=list)
    incidental_findings: List[IncidentalFinding] = Field(default_factory=list)

    metadata: CaseMetadata = Field(default_factory=CaseMetadata)

    model_config = {
        "extra": "forbid",  # رفض أي حقل غير معرَّف صراحة؛ يمنع تسرّب بيانات تعريفية عرضية
        "validate_assignment": True,
    }

    # ------------------------------------------------------------------
    # تحقق صارم من Case ID لمنع أي معرّف قد يحمل دلالة شخصية
    # ------------------------------------------------------------------
    @field_validator("case_id")
    @classmethod
    def _validate_case_id(cls, v: str) -> str:
        if not CASE_ID_PATTERN.match(v):
            raise ValueError(
                "case_id يجب أن يطابق النمط 'MS-CASE-XXXXXXXX' "
                "(أحرف إنجليزية كبيرة وأرقام فقط، 4-32 خانة بعد البادئة)."
            )
        return v

    # ------------------------------------------------------------------
    # دالة مساعدة: فحص اكتمال أولي خفيف (لا تُقرر علاجاً ولا تشخيصاً)
    # ------------------------------------------------------------------
    def compute_basic_completeness(self) -> float:
        """
        تحسب نسبة اكتمال تقريبية بناءً على توفر عناصر أساسية من كل محور.
        هذه الدالة إحصائية بحتة (data completeness)، ولا علاقة لها بأي
        استنتاج إكلينيكي؛ تُستخدم لاحقاً لتوليد CareGapFlag تلقائياً في pipeline.py.
        """
        checks = [
            self.disease_course.disease_course != DiseaseCourse.UNKNOWN,
            self.disease_course.current_edss is not None,
            len(self.symptoms.symptoms) > 0,
            len(self.mri.studies) > 0,
            self.labs_biomarkers.ocb_status != OCBStatus.NOT_TESTED,
            self.labs_biomarkers.jcv_antibody_status != JCVAntibodyStatus.NOT_TESTED,
            len(self.treatment_history.dmt_history) > 0
            or self.disease_course.disease_course == DiseaseCourse.RIS,
        ]
        completeness = round(100.0 * sum(1 for c in checks if c) / len(checks), 1)
        self.metadata.data_completeness_percent = completeness
        return completeness


# ============================================================================
# دالة تحقق مستقلة لإعادة الاستخدام (مثال: عند استقبال JSON من الواجهة الأمامية)
# ============================================================================

def parse_clinical_case(raw: dict) -> ClinicalCase:
    """
    يحوّل قاموس JSON خام (مثلاً من index.html عبر POST /analyze) إلى كائن
    ClinicalCase مُتحقق منه بالكامل. يرفع pydantic.ValidationError عند أي
    خطأ في البنية أو انتهاك لأي قيد (سيُلتقط لاحقاً في main.py كـ HTTP 422).
    """
    return ClinicalCase.model_validate(raw)


__all__ = [
    "SCHEMA_VERSION",
    "DiseaseCourse",
    "DiseaseActivityStatus",
    "ProgressionStatus",
    "FunctionalSystem",
    "SymptomSeverity",
    "LesionLocation",
    "MRISequenceQuality",
    "OCBStatus",
    "JCVAntibodyStatus",
    "DMTClass",
    "DiscontinuationReason",
    "PregnancyStatus",
    "RelapseRecord",
    "DiseaseCourseAxis",
    "SymptomEntry",
    "SymptomsAxis",
    "MRILesionFinding",
    "MRIStudy",
    "MRIAxis",
    "NfLResult",
    "LabsBiomarkersAxis",
    "DMTHistoryEntry",
    "Contraindication",
    "TreatmentHistoryAxis",
    "CareGapFlag",
    "IncidentalFinding",
    "CaseMetadata",
    "ClinicalCase",
    "parse_clinical_case",
]
