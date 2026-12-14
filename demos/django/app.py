"""A whole Django project in one file: a model, the ORM, URL routing, views, templates."""
import sys

import django
from django.conf import settings

settings.configure(
    DEBUG=True,
    SECRET_KEY="not-secret",
    ROOT_URLCONF=__name__,
    ALLOWED_HOSTS=["*"],
    INSTALLED_APPS=["django.contrib.contenttypes", "django.contrib.auth"],
    DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": "file:passdemo?mode=memory&cache=shared", "OPTIONS": {"uri": True}}},
    TEMPLATES=[{"BACKEND": "django.template.backends.django.DjangoTemplates"}],
    DEFAULT_AUTO_FIELD="django.db.models.BigAutoField",
)
django.setup()

from django.db import connection, models
from django.http import JsonResponse
from django.template import engines
from django.urls import path


class Book(models.Model):
    title = models.CharField(max_length=100)
    pages = models.IntegerField()

    class Meta:
        app_label = "auth"   # borrow an installed app, to keep this to one file


def book_list(request):
    minimum = int(request.GET.get("min", 0))
    books = Book.objects.filter(pages__gte=minimum).order_by("-pages")
    return JsonResponse({"books": [{"title": b.title, "pages": b.pages} for b in books]})


def home(request):
    template = engines["django"].from_string("<h1>{{ count }} book{{ count|pluralize }}</h1>")
    return django.http.HttpResponse(template.render({"count": Book.objects.count()}))


urlpatterns = [path("", home), path("books/", book_list)]

if __name__ == "__main__":
    with connection.schema_editor() as editor:
        editor.create_model(Book)
    Book.objects.bulk_create([Book(title="Dune", pages=612), Book(title="Emma", pages=474), Book(title="Ubik", pages=202)])
    if len(sys.argv) > 1 and sys.argv[1] == "runserver":
        from django.core.management import execute_from_command_line
        execute_from_command_line([sys.argv[0], "runserver", "--noreload", "127.0.0.1:8765"])
    else:
        from django.test import Client
        client = Client()
        print("django", django.get_version())
        print(client.get("/").content.decode())
        response = client.get("/books/", {"min": 300})
        print(response.status_code, response.json())
        print(client.get("/missing/").status_code)
