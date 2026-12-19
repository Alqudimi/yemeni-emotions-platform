# منصة تحليل المشاعر للعربية اليمنية — Yemeni Emotions Platform

<div dir="rtl">

منصة **Bakcend** كاملة ومُجهّزة للإنتاج، مبنية بـ **Django + DRF**، لتشغيل واستخدام مجموعة نماذج تحليل المشاعر لللهجة اليمنية من المستودع [`eng7mi/yemeni-emotion-analysis-pro`](https://huggingface.co/eng7mi/yemeni-emotion-analysis-pro) (المستودع المصدري: [`Alqudimi/yemeni-emotion-analysis-pro`](https://github.com/Alqudimi/yemeni-emotion-analysis-pro)) — **للقراءة فقط**، بدون أي إعادة تدريب أو تعديل.

## ماذا تقدم المنصة؟

| الميزة | التفاصيل |
|---|---|
| **اختيار النموذج** | 33 نموذجاً: أفراد (MARBERTv2, CAMeLBERT, QARiB, SaudiBERT, AraBERT, AraELECTRA, XLM-R, mDeBERTa, BGE-M3, Qwen3-LoRA…) + خلاطات (Ensemble) + نماذج مقطّرة (Distilled) |
| **عائلتان للتصنيف** | **v3**: 6 مشاعر (إيجابي، محايد، مودة، غضب، حزن، خوف) — **v2**: 13 شعوراً (فكاهة، شوق، فخر، حزن، غضب، حب، امتنان، إعجاب، أمل، دهشة، خوف، فرح + محايد) |
| **تصنيف متعدد الوسوم** | كل نص يحصل على شعور أساسي + مشاعر متعددة مع قيود التصنيف الأصلية (محايد حصري، 1-2 وسوم) |
| **تحميل ذكي** | تنزيل Checkpoints عند الطلب من HuggingFace مع تخزين محلي دائم + تحويل Backbones القديمة إلى safetensors |
| **ذاكرة LRU** | كاش مؤشرات التنبؤ مع إخلاء تلقائي حسب الاستخدام — استدلال سريع دون إعادة تحميل |
| **واجهات REST موثقة** | Swagger/ReDoc تلقائي + مصادقة JWT + مفاتيح API + تحديد معدل الطلبات + سجلات مُهيكلة |
| **تحليلات** | سجل كامل للتنبؤات + توزيع المشاعر + إحصاءات الاستخدام لكل نموذج |
| **جاهزية إنتاج** | Docker + docker-compose + CI + Health checks + أمان إنتاجي (HSTS, CORS, cookies آمنة) |

## البدء السريع

```bash
# 1) البيئة
cp .env.example .env          # عدّل المفاتيح (ضع HF_TOKEN الخاص بك)
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # أو نسخة CUDA
pip install -r requirements.txt

# 2) قاعدة البيانات + الكتالوج
python manage.py migrate
python manage.py seed_models

# 3) مستخدم مشرف تجريبي + مفتاح API
python manage.py create_demo_admin

# 4) التشغيل
python manage.py runserver
```

ثم افتح:

- الواجهة التفاعلية: `http://localhost:8000/api/docs/`
- تصفح النماذج: `http://localhost:8000/api/v1/models/`
- أول تنبؤ (سيُنزّل النموذج تلقائياً في الطلب الأول):
```bash
curl -X POST http://localhost:8000/api/v1/predict/ \
  -H "Content-Type: application/json" \
  -d '{"text": "الحمدلله ربنا وفقنا 🎉", "family": "v3", "kind": "distilled"}'
```

> 💡 لتسريع أول طلب: `python manage.py download_models --family v3 --kind distilled`

## اختيار النموذج في الطلبات

```
POST /api/v1/predict/
{
  "text": "…",                    # أو "texts": ["…", "…"]
  "model": "student_distilled_v3",  # خيار 1: معرّف النموذج بالضبط
  # "family": "v3",                # خيار 2: العائلة (v2|v3)
  # "kind":   "distilled"          #          + النوع (single|ensemble|distilled)
}
```

قواعد الاختيار: `model` الصريح له الأولوية، ثم `family+kind` (يختار الأفضل جودة)، ثم الافتراضي (`ENGINE_DEFAULT_VARIANT`).

### أشهر المعرّفات

| المعرّف | النوع | الاستخدام الأمثل |
|---|---|---|
| `v3_ensemble` | خليط 10 نماذج | أعلى دقة لـ 6 مشاعر (F1=0.916) — افتراضي |
| `student_distilled_v3` | مقطر | دقة قريبة من الخليط بثلث الحجم — الأفضل للإنتاج الاقتصادي |
| `marbertv2_v3` | فردي | أفضل نموذج فردي v3 |
| `v2_ensemble` | خليط 10 نماذج | 13 شعوراً دقيقاً (فكاهة، شوق، فخر…) |
| `student_distilled_v2` | مقطر | 13 شعوراً بخط خفيف |

قائمة كاملة: `GET /api/v1/models/` (قابلة للفلترة `?family=v3&kind=single`).

## المعمارية

```
yemeni_emotions_platform/
├── config/            إعدادات Django مقسّمة (base/dev/prod/test) + urls + asgi/wsgi
├── engine/            طبقة الاستدلال — الجزء الوحيد الذي يعرف torch/transformers
│   ├── catalog.py     كتالوج ثابت للنماذج (catalog.json = الحقيقة الوحيدة)
│   ├── download.py    مخزن محلي + تنزيل من HF (checkpoints/ensembles)
│   ├── compat.py      تحويل backbones القديمة .bin → safetensors (torch≥2.6)
│   ├── predictors.py  غلاف موحّد v2/v3 مع كاليبريشن upstream
│   ├── registry.py    كاش LRU thread-safe للمؤشرات المحمّلة
│   ├── resolution.py  تحويل طلب المستخدم → نموذج جاهز (أقفال لكل مفتاح)
│   └── api.py         الواجهة العامة الصغيرة (ModelEngine, EngineResult)
├── apps/
│   ├── core/          pagination، معالج أخطاء موحّد، middleware، سجلات
│   ├── accounts/      مستخدمون + أدوار + JWT + مفاتيح API (SHA-256)
│   ├── catalog/       مرايا قاعدة البيانات للكتالوج + endpoints للتصفح
│   ├── predictions/   تنبؤ + warmup + سجل شخصي + تخزين كامل الاحتمالات
│   └── analytics/     إحصاءات الاستخدام وتوزيع المشاعر (مشرفون)
├── vendor/            حزمتا upstream v2/v3 — للقراءة فقط، لا تُعدَّلان
├── deploy/            Dockerfile + docker-compose + entrypoint
└── docs/              توثيق تفصيلي (معمارية، API، نشر، نماذج)
```

**قاعدة الحدود**: `apps/*` لا تستورد torch أبداً — كل ML خلف `engine.api`. هذا ما يجعل الاختبارات سريعة والواجهة قابلة للاستبدال.

## المصادقة

| الطريقة | التفعيل | ملاحظات |
|---|---|---|
| **JWT** | `POST /api/v1/auth/login/` | access 60 دقيقة + refresh 7 أيام (قابلة للضبط) |
| **مفتاح API** | header `X-API-Key: yem_…` | يُعرض مرة واحدة عند الإنشاء؛ يُخزّن SHA-256 |
| **مجهول** | `/predict/` فقط | يُتحكم به عبر `ENGINE_ALLOW_ANON_PREDICT` |

## الاختبارات

```bash
pytest apps -m "not smoke" -q     # 32 اختبار API/محرك (سريعة، بدون torch)
pytest apps -m smoke -q           # اختبارات حقيقية بنموذج فعلي (تتطلب تنزيلاً مسبقاً)
```

## النشر

```bash
cd deploy
export DJANGO_SECRET_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(64))")
docker compose up -d --build
```

راجع [docs/deployment.md](docs/deployment.md) للتفاصيل (GPU، النماذج المسبقة، الأمان).

## الترخيص والاعتمادات

- نماذج ML: `eng7mi/yemeni-emotion-analysis-pro` — Apache-2.0 — بإشراف **Abdulaziz Mohammed Alqudimi (Alqudimi)**.
- هذه المنصة تستهلك النماذج **للقراءة فقط** كما هي، وتحترم كاليبريشن upstream بالضبط (درجات الحرارة، العتبات، أوزان الخلطة، فك التشفير المقيّد).

</div>
