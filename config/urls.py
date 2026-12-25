from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import include, path, re_path
from django.views.static import serve

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", include("auditor.urls")),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
else:
    # Runtime files that WhiteNoise does not index. Suitable for a local demo;
    # put a web server or object storage in front for public hosting.
    urlpatterns += [
        re_path(r"^media/(?P<path>.*)$", serve, {"document_root": settings.MEDIA_ROOT}),
        re_path(r"^static/charts/(?P<path>.*)$", serve,
                {"document_root": settings.BASE_DIR / "static" / "charts"}),
    ]