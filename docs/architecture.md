<div dir="rtl">

# المعمارية التفصيلية

## نظرة عامة

النظام من طبقتين مفصولتين تماماً:

1. **طبقة الويب** (`apps/*` + `config/`): Django/DRF، قواعد بيانات، مصادقة، تحديد معدل — لا تعرف شيئاً عن torch.
2. **طبقة الاستدلال** (`engine/`): كل ما يتعلق بالنماذج — التحميل، الكاش، التوافق، الدقة.

الاتصال بينهما يمرّ عبر `engine.api` (واجهة صغيرة: `ModelEngine`, `EngineResult`). هذا الفصل هو ما يضمن قابلية التوسع: يمكن استبدال الويب بـ gRPC أو إضافة عامل Celery دون لمس المحرك، والعكس صحيح.

## تدفق طلب التنبؤ

```
POST /api/v1/predict/
  │
  ├─ PredictRequestSerializer       تحقق صارم: نص/نصوص، حدود الطول، عدم الجمع بين الحقلين
  │
  ├─ engine.api.ModelEngine.predict
  │    │
  │    ├─ resolution.resolve_variant     model > family+kind > default
  │    │
  │    ├─ registry.get(engine_key)       كاش LRU: هل النموذج حي؟
  │    │    └─ نعم → استخدمه مباشرة
  │    │       لا → قفل per-key →
  │    │          compat.ensure_backbone     (تحويل .bin القديمة مرة واحدة)
  │    │          download.ensure_checkpoint (تنزيل عند الطلب، إعادة كتابة backbone محلياً)
  │    │          predictors.load_*          (بناء المؤشر + كاليبريشن upstream)
  │    │          registry.put              (تخزين في الكاش)
  │    │
  │    └─ predictor.predict(texts)     استدلال فعلي (batch داخلي)
  │         └─ upstream v2/v3: preprocessing Misar → tokenize_head_tail → dual-head →
  │            temperature/logit-adjust/fusion/thresholds → decode with constraints
  │
  ├─ Persist: PredictionRequest + PredictionRecord(bulk)   (لا يفشل الطلب أبداً بسبب DB)
  │
  └─ 200 PredictResponseSerializer: نموذج + وسوم + نتائج + توقيت + cached
```

## لماذا هذه القرارات؟

| القرار | السبب |
|---|---|
| **catalog.json كمصدر وحيد للحقيقة** | توليد عناصر قاعدة البيانات والكتالوج من ملف واحد يمنع انحراف الاثنين؛ إعادة توليده سكربت واحد |
| **vendor/ للقراءة فقط** | كود upstream يعمل ومُختبر ومطابق للمستودع؛ أي تعديل يكسر التطابق مع نتائج التقييم المنشورة |
| **تحويل backbones إلى safetensors** | torch≥2.6 يرفض `.bin` القديمة بـ weights_only=True؛ التحويل مرة واحدة يحل المشكلة نهائياً ويعمل دون bitsandbytes |
| **قفل per-key عند التحميل** | منع تحميلين متزامنين لنفس النموذج الثقيل في خيوط gunicorn المتعددة |
| **إعادة كتابة backbone في metrics.json** | كود upstream يقرأ `meta["backbone"]`؛ التوجيه للنسخة المحلية يحافظ على كوده دون تعديل |
| **LRU مع TTL** | التوازن بين سرعة الاستجابة وحدود RAM: النماذج الخاملة تُحرَّر |
| **فشل DB لا يفشل التنبؤ** | `_persist` يُسجّل تحذيراً فقط؛ خدمة التنبؤ أهم من التخزين |
| **API keys بـ SHA-256** | تسريب قاعدة البيانات لا يكشف المفاتيح؛ raw يُعرض مرة واحدة فقط |

## التوسع المستقبلي (جاهز بالتصميم)

- **نموذج v4 جديد**: أضف مدخلاً في `scripts/build_catalog.py` → أعد توليد catalog.json → `seed_models`. لا كود جديد مطلوب في apps أو engine.
- **Celery للدفعات الكبيرة**: طبقة engine آمنة للخيوط بالكامل؛ ضع `engine.api` في مهمة worker مباشرة.
- **GPU متعدد**: `ENGINE_DEVICE=cuda:1` لكل عامل + توسيع `_engine_key` بمعرف الجهاز.
- **نسخة gRPC/GraphQL**: طبقة apps تستبدل دون لمس engine.

</div>
