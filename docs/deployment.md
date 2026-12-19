<div dir="rtl">

# دليل النشر

## 1) متطلبات البيئة

| العنصر | الأدنى | موصى به (إنتاج) |
|---|---|---|
| CPU | 2 cores | 4+ cores |
| RAM | 4 GB | 8 GB+ (نموذج محمّل واحد ≈ 700MB–2.5GB) |
| القرص | 2 GB (نموذج واحد) | 20+ GB (كل النماذج) |
| Python | 3.12 | 3.12 |
| GPU | لا (CPU يعمل) | CUDA اختياري يسرّع الاستدلال 5-10x |

## 2) النشر بـ Docker (الطريقة القياسية)

```bash
cd deploy
cp ../.env.example ../.env
# ضع في ../.env: DJANGO_SECRET_KEY قوي + HF_TOKEN + DJANGO_ALLOWED_HOSTS
docker compose up -d --build
docker compose logs -f web
```

الخدمات: `web` (Django+gunicorn) · `db` (PostgreSQL 16) · `redis` (كاش/عامل طوابير).
المجلدات الدائمة: `models_data` (النماذج المنزّلة)، `static_data`، `pgdata`.

### متغيرات مهمة

| المتغير | الوظيفة |
|---|---|
| `HF_TOKEN` | توكن HuggingFace (للتنزيل من مستودعك الخاص) |
| `DOWNLOAD_DEFAULT_MODELS` | نموذج يُحمّل تلقائياً عند إقلاع الحاوية |
| `ENGINE_DEVICE` | `auto` / `cpu` / `cuda` |
| `ENGINE_MODEL_CACHE_SIZE` | عدد النماذج المحمّلة في RAM (LRU) |
| `GUNICORN_WORKERS` | عدد العمليات (كل عامل يحمّل نماذجه الخاصة!) |

> ⚠️ **تنبيه RAM**: كل عامل gunicorn يحمّل نسخة من النموذج. مع 8GB RAM استخدم `GUNICORN_WORKERS=2` و`ENGINE_MODEL_CACHE_SIZE=2-3`.

### GPU (اختياري)

استخدم صورة أساس بـ CUDA (مثل `nvidia/cuda:12.4-runtime-ubuntu22.04`) وثبّت `torch` من فهرس cu124، ثم أضف في compose:

```yaml
web:
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: 1
            capabilities: [gpu]
```

## 3) النشر اليدوي (بدون Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export DJANGO_SETTINGS_MODULE=config.settings.prod
export DJANGO_SECRET_KEY=$(python -c "import secrets;print(secrets.token_urlsafe(64))")

python manage.py migrate
python manage.py seed_models
python manage.py collectstatic --noinput
python manage.py download_models --model student_distilled_v3   # اختياري: تسريع أول طلب

gunicorn config.wsgi:application --bind 0.0.0.0:8000 --workers 2 --threads 4
```

ضع gunicorn خلف nginx (ملف nginx جاهز: `deploy/nginx.conf`).

## 4) بعد النشر — تحقق

```bash
curl -f http://localhost:8000/healthz/                        # 200
curl http://localhost:8000/api/v1/models/ | head -c 300      # الكتالوج
curl -X POST http://localhost:8000/api/v1/predict/ -H "Content-Type: application/json" \
     -d '{"text":"الحمد لله","family":"v3","kind":"distilled"}'
```

## 5) التشغيل والصيانة

| المهمة | الأمر |
|---|---|
| مزامنة كتالوج بعد إضافة نماذج | `python manage.py seed_models --revision seed-2` |
| تنزيل نموذج مسبقاً | `python manage.py download_models --model <slug> --with-backbones` |
| مستخدم مشرف إنتاجي | `python manage.py createsuperuser` |
| نسخ احتياطي | قاعدة البيانات + مجلد `MODELS_ROOT` (اختياري: يُعاد تنزيله) |
| ترقية | `git pull && pip install -r requirements.txt && python manage.py migrate && python manage.py seed_models` |

## 6) الأمان في الإنتاج

- `config.settings.prod` يرفض مفاتيح غير آمنة ويفرض HSTS وcookies آمنة.
- فعّل HTTPS على مستوى الموازن (nginx) و`SECURE_PROXY_SSL_HEADER` مُهيأ مسبقاً.
- `HF_TOKEN` يُستخدم فقط للتنزيل؛ لا يُطلبه الاستدلال بعد التنزيل.
- مفاتيح API مخزّنة SHA-256 — استبدلها دورياً عبر حذف القديم وإنشاء جديد.

</div>
