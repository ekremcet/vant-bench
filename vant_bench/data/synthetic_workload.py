"""Self-authored Apache-2.0 synthetic cascaded workload for zero-download CPU runs.

Provides 16 multi-domain voice-agent turns with JSON tool schemas and critical slot
values so ``vant-bench smoke``, ``score-cascaded``, ``submit run``, and quickstart
scenarios execute from scratch without external datasets or pre-computed tables.
Download the full benchmark workload and live trace archive from Hugging Face via
``vant-bench download``.
"""

from __future__ import annotations

TOOL_SCHEMAS: dict[str, list[dict]] = {
    "ecommerce": [
        {
            "type": "function",
            "function": {
                "name": "track_order",
                "description": "Track an e-commerce order status by order ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_order",
                "description": "Cancel an e-commerce order by order ID and reason.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "reason": {"type": "string", "enum": ["delayed", "wrong_item", "changed_mind"]},
                    },
                    "required": ["order_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "process_refund",
                "description": "Issue a refund amount in dollars for an order ID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "amount": {"type": "integer"},
                    },
                    "required": ["order_id", "amount"],
                },
            },
        },
    ],
    "travel": [
        {
            "type": "function",
            "function": {
                "name": "check_flight",
                "description": "Check flight status by flight ID and cabin class.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "flight_id": {"type": "string"},
                        "cabin": {"type": "string", "enum": ["economy", "business", "first"]},
                    },
                    "required": ["flight_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "book_hotel",
                "description": "Book a hotel room for a number of nights and guests.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "enum": ["seattle", "austin", "boston", "chicago"]},
                        "nights": {"type": "integer"},
                        "guests": {"type": "integer"},
                    },
                    "required": ["city", "nights"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "change_seat",
                "description": "Change an airline seat reservation to window or aisle.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "booking_id": {"type": "string"},
                        "preference": {"type": "string", "enum": ["window", "aisle"]},
                    },
                    "required": ["booking_id", "preference"],
                },
            },
        },
    ],
    "scheduling": [
        {
            "type": "function",
            "function": {
                "name": "book_table",
                "description": "Book a restaurant table for a party size and seating area.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "party_size": {"type": "integer"},
                        "seating": {"type": "string", "enum": ["patio", "indoor", "bar"]},
                    },
                    "required": ["party_size", "seating"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "schedule_meeting",
                "description": "Schedule a team meeting with a duration in minutes and priority.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "duration_minutes": {"type": "integer"},
                        "priority": {"type": "string", "enum": ["low", "normal", "urgent"]},
                    },
                    "required": ["duration_minutes", "priority"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "set_alarm",
                "description": "Set a morning wake-up alarm hour and repeat cadence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hour": {"type": "integer"},
                        "cadence": {"type": "string", "enum": ["once", "weekdays", "daily"]},
                    },
                    "required": ["hour", "cadence"],
                },
            },
        },
    ],
    "support": [
        {
            "type": "function",
            "function": {
                "name": "open_ticket",
                "description": "Open a technical support ticket for a device ID and severity.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device_id": {"type": "string"},
                        "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                    },
                    "required": ["device_id", "severity"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "reset_router",
                "description": "Reboot a network router by device ID after delay seconds.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "device_id": {"type": "string"},
                        "delay_seconds": {"type": "integer"},
                    },
                    "required": ["device_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "upgrade_plan",
                "description": "Upgrade a subscriber account tier and seat count.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tier": {"type": "string", "enum": ["starter", "pro", "enterprise"]},
                        "seats": {"type": "integer"},
                    },
                    "required": ["tier", "seats"],
                },
            },
        },
    ],
}

SYNTHETIC_CLIPS: list[dict] = [
    {
        "name": "syn_ecom_01",
        "domain": "ecommerce",
        "text": "Hi, can you track my order please? The order ID is A B C 1 2 3.",
        "calls": [{"function": "track_order", "args": {"order_id": "ABC123"}}],
    },
    {
        "name": "syn_ecom_02",
        "domain": "ecommerce",
        "text": "Please cancel my order K L M 4 0 9 because the shipment was delayed.",
        "calls": [{"function": "cancel_order", "args": {"order_id": "KLM409", "reason": "delayed"}}],
    },
    {
        "name": "syn_ecom_03",
        "domain": "ecommerce",
        "text": "I need you to process a refund of 45 dollars for order R T Y 8 8 2.",
        "calls": [{"function": "process_refund", "args": {"order_id": "RTY882", "amount": 45}}],
    },
    {
        "name": "syn_ecom_04",
        "domain": "ecommerce",
        "text": "Could you track order P Q R 5 1 7 and tell me when it arrives?",
        "calls": [{"function": "track_order", "args": {"order_id": "PQR517"}}],
    },
    {
        "name": "syn_travel_01",
        "domain": "travel",
        "text": "Please check flight status for flight U A 2 4 8 in economy cabin.",
        "calls": [{"function": "check_flight", "args": {"flight_id": "UA248", "cabin": "economy"}}],
    },
    {
        "name": "syn_travel_02",
        "domain": "travel",
        "text": "Book a hotel in Seattle for 3 nights and 2 guests starting Friday.",
        "calls": [{"function": "book_hotel", "args": {"city": "seattle", "nights": 3, "guests": 2}}],
    },
    {
        "name": "syn_travel_03",
        "domain": "travel",
        "text": "Can you change my seat to a window seat on booking B K 9 3 1?",
        "calls": [{"function": "change_seat", "args": {"booking_id": "BK931", "preference": "window"}}],
    },
    {
        "name": "syn_travel_04",
        "domain": "travel",
        "text": "Book a hotel room in Boston for 4 nights and 1 guest near the station.",
        "calls": [{"function": "book_hotel", "args": {"city": "boston", "nights": 4, "guests": 1}}],
    },
    {
        "name": "syn_sched_01",
        "domain": "scheduling",
        "text": "Please book a restaurant table for 4 people on the patio tonight.",
        "calls": [{"function": "book_table", "args": {"party_size": 4, "seating": "patio"}}],
    },
    {
        "name": "syn_sched_02",
        "domain": "scheduling",
        "text": "Schedule a team meeting for 30 minutes with urgent priority.",
        "calls": [{"function": "schedule_meeting", "args": {"duration_minutes": 30, "priority": "urgent"}}],
    },
    {
        "name": "syn_sched_03",
        "domain": "scheduling",
        "text": "Set a wake up alarm for hour 7 on weekdays please.",
        "calls": [{"function": "set_alarm", "args": {"hour": 7, "cadence": "weekdays"}}],
    },
    {
        "name": "syn_sched_04",
        "domain": "scheduling",
        "text": "Book an indoor table for 6 guests at the bistro.",
        "calls": [{"function": "book_table", "args": {"party_size": 6, "seating": "indoor"}}],
    },
    {
        "name": "syn_sup_01",
        "domain": "support",
        "text": "Open a high severity support ticket for device D E V 7 0 4.",
        "calls": [{"function": "open_ticket", "args": {"device_id": "DEV704", "severity": "high"}}],
    },
    {
        "name": "syn_sup_02",
        "domain": "support",
        "text": "Please reset router N E T 3 1 5 with a delay of 10 seconds.",
        "calls": [{"function": "reset_router", "args": {"device_id": "NET315", "delay_seconds": 10}}],
    },
    {
        "name": "syn_sup_03",
        "domain": "support",
        "text": "Upgrade our subscription plan to pro tier with 12 seats.",
        "calls": [{"function": "upgrade_plan", "args": {"tier": "pro", "seats": 12}}],
    },
    {
        "name": "syn_sup_04",
        "domain": "support",
        "text": "Open a medium severity support ticket for device S R V 6 2 0.",
        "calls": [{"function": "open_ticket", "args": {"device_id": "SRV620", "severity": "medium"}}],
    },
]


def load_synthetic_clips(limit: int | None = None) -> list[dict]:
    """Return built-in synthetic cascaded workload turns with attached domain tool schemas."""
    items = [
        {
            "name": row["name"],
            "domain": row["domain"],
            "text": row["text"],
            "calls": row["calls"],
            "schemas": TOOL_SCHEMAS[row["domain"]],
        }
        for row in SYNTHETIC_CLIPS
    ]
    return items[:limit] if limit is not None else items
