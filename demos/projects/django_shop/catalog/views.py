from django.http import JsonResponse

from .pricing import count_valid, price_table


def index(request):
    return JsonResponse({"shop": "open"})


def cards(request):
    count = int(request.GET.get("count", "60000"))
    return JsonResponse({"checked": count, "valid": count_valid(4000000000000000, count)})


def prices(request):
    largest = int(request.GET.get("largest", "1500"))
    return JsonResponse({"largest": largest, "total_cents": price_table(largest, 1999)})
