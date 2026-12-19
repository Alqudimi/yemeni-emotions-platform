<div dir="rtl">

# مرجع واجهات REST API

الأساس: `/api/v1` — الواجهة التفاعلية: `/api/docs/` (Swagger) و `/api/redoc/`.

## المصادقة

### إنشاء حساب
```
POST /api/v1/auth/register/
{ "username": "…", "password": "…", "email": "…" }
→ 201 {id, username, role, …}
```

### تسجيل الدخول (JWT)
```
POST /api/v1/auth/login/
{ "username": "…", "password": "…" }
→ 200 {access, refresh}     (يحمل payload: role, username)
```

### تجديد التوكن
```
POST /api/v1/auth/refresh/   {refresh}  → {access, refresh}
```

### بياناتي
```
GET/PATCH /api/v1/auth/me/        (JWT أو مفتاح API)
```

### مفاتيح API
```
GET    /api/v1/auth/api-keys/           قائمة مفاتيحي
POST   /api/v1/auth/api-keys/           {name, expires_at?} → المفتاح الخام يظهر مرة واحدة
DELETE /api/v1/auth/api-keys/{id}/      تعطيل (soft-delete)
```

الاستخدام: `X-API-Key: yem_…` في أي طلب.

## التنبؤ

### تحليل نصوص
```
POST /api/v1/predict/
{
  "text":  "…",                     # أو "texts": ["…", …] حتى 128 نصاً
  "model": "student_distilled_v3",  # أو family+kind بدلاً عنه
}
```

الاستجابة:
```json
{
  "model": {"id": "…", "family": "v3", "kind": "distilled", "display_name": "…"},
  "labels": [{"id": 0, "name": "POSITIVE", "name_ar": "إيجابي …"}, …],
  "results": [
    {
      "text": "…",
      "primary_emotion": "POSITIVE",
      "primary_emotion_ar": "إيجابي (فرح / أمل / فخر / إعجاب / امتنان)",
      "primary_confidence": 0.98,
      "active_emotions": ["POSITIVE"],
      "active_emotions_ar": ["…"],
      "primary_probabilities": {"POSITIVE": 0.98, "NEUTRAL": 0.01, …},
      "multilabel_probabilities": {…}
    }
  ],
  "inference_ms": 208.1,
  "cached_model": true
}
```

**الأخطاء**: `400` نص مفقود/فارغ/طويل جداً أو تجاوز الحد · `404` نموذج غير معروف · `429` تجاوز معدل الطلبات.

### الإحماء (مشرفون)
```
POST /api/v1/predict/warmup/   {model?|family?+kind?}
```

### سجل تنبؤاتي
```
GET /api/v1/predict/history/      (JWT/مفتاح — طلبات المستخدم الحالي فقط)
```

## الكتالوج

```
GET /api/v1/models/families/               عائلتان + وسوم كل عائلة
GET /api/v1/models/?family=v3&kind=single   تصفح + فلاتر
GET /api/v1/models/{slug}/                 تفاصيل نموذج + جودته الحقيقية
GET /api/v1/engine/overview/               حالة المحرك (مشرفون): جهاز، كاش، عدادات
```

## التحليلات (مشرفون)

```
GET /api/v1/analytics/summary/             إجماليات: طلبات، نصوص، لكل نموذج
GET /api/v1/analytics/emotions/?model=&days=   توزيع المشاعر المخزّنة
```

## عام

```
GET /healthz/          فحص حيوية (بدون مصادقة): {"status": "ok", "database": "up"}
GET /api/schema/       OpenAPI 3
```

## تحديد المعدل (افتراضي، قابل للضبط في .env)

| النطاق | الحد |
|---|---|
| مستخدم مجهول | 30/ساعة |
| مستخدم مسجّل | 120/ساعة |
| التنبؤ | 60/دقيقة |

</div>
