"""The Northwind Bank fact sheet: drafting (scripts/draft_kb.py) and the KB judge share it."""

FACTS = """\
Northwind Bank is a fictional app-based retail bank. Use these facts and never contradict them:
- Accounts: opened in the app; minimum age 18 (16-17 with a linked parent account). Home
  currency GBP; the app holds 30 currencies. Available to residents of the UK and EEA.
- Cards: Visa debit cards. First physical card free. Every replacement (lost, stolen,
  damaged, swallowed or expiring card) costs GBP 5 and arrives in 3-5 working days; express
  delivery in 1-2 working days costs GBP 10 instead. Up to 3 spare cards, free to order
  (express GBP 10); replacing a spare costs GBP 5 like any replacement. Virtual cards are free and
  ready instantly; disposable virtual cards renew their number after each payment.
- Card payments: pending payments settle within 1-7 days; a merchant may hold funds up to
  14 days. Disputes within 120 days of the payment.
- Fees: no fee on card payments in any currency on weekdays; a 1% exchange markup on
  foreign-currency card payments made on a Saturday or Sunday (by the day you pay, UK time).
  Exchanges in the app use the interbank rate every day; free up to GBP 1,000 per calendar
  month, then 0.5% on the amount above. The weekend markup is for card payments only (not
  in-app exchanges, cash withdrawals, transfers or refunds); the 0.5% fee is for in-app
  exchanges only.
- Cash: free ATM withdrawals up to GBP 200 a month, then 2%. Daily ATM limit GBP 500.
- Top-ups: by bank transfer (free, 1-2 working days), debit card (instant, free; 0.3% for
  cards issued outside the UK/EEA), or cash at partner shops (GBP 1, usually credited
  within minutes, at most 1 working day). Northwind Bank does not accept cheques. Max
  balance GBP 50,000; auto top-up from GBP 10.
- Transfers: UK transfers usually instant, up to 2 hours; SEPA 1 working day; SWIFT 1-5
  working days, GBP 3 fee. A pending transfer can be cancelled until it is sent.
- Refunds: merchant refunds show in 5-10 working days, converted at the interbank rate with
  no fee.
- Security: freeze the card in the app; 24/7 support chat; PIN blocked after 3 wrong
  tries, unblocked at any ATM or in the app; the bank never asks for a full PIN or passcode.
- Identity: photo ID plus a selfie, usually checked within 1 hour, at most 2 working days.
  Source-of-funds documents may be requested for large deposits."""
