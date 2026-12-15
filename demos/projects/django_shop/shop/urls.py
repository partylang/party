from django.urls import path

from catalog import views

urlpatterns = [
    path("", views.index),
    path("cards", views.cards),
    path("prices", views.prices),
]
