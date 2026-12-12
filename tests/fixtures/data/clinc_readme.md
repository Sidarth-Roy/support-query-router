---
license:
- cc-by-3.0
pretty_name: CLINC150 fixture
dataset_info:
- config_name: small
  features:
  - name: text
    dtype: string
  - name: intent
    dtype:
      class_label:
        names:
          '0': weather
  splits:
  - name: validation
    num_examples: 10
- config_name: plus
  features:
  - name: text
    dtype: string
  - name: intent
    dtype:
      class_label:
        names:
          '0': book_flight
          '1': flight_status
          '2': lost_luggage
          '3': carry_on
          '4': oos
          '5': international_visa
          '6': plug_type
          '7': exchange_rate
          '8': timezone
          '9': vaccines
          '10': book_hotel
          '11': car_rental
          '12': translate
          '13': travel_suggestion
          '14': travel_alert
          '15': travel_notification
          '16': weather
  splits:
  - name: validation
    num_examples: 10
---

# Fixture dataset card

A tiny stand-in for the CLINC150 card, used by unit tests.
