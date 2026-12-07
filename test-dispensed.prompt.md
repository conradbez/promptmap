How do we target cafe's in Perth for 24/7 vending machine installed outside with USB C power requirements

# Dispensed: vending as a service

- **Traditional vending machines don't fit niche and low-volume sellers, so that market goes unserved**
  - A standard machine costs several thousand dollars upfront, which only makes sense for high-turnover products like drinks and snacks
  - The machines come in fixed shapes and sizes, so odd-shaped or specialty items (e.g. ZeroFork's reusable cutlery) can't be sold in them at all

- **Dispensed cuts the upfront cost of a machine by about 10x: from $200 AUD per unit, custom-sized**
  - The machine is a six-panel riveted shell made to the customer's size, built from simple parts instead of a mass-produced cabinet
  - An off-the-shelf ESP32-C3 controller with an IR beam vend sensor replaces proprietary vending electronics

- **Every machine is designed to fit the product, so it can sell things other machines can't**
  - An online configurator lets customers set dimensions from 20 to 50 cm and generates the CAD model and quote straight away
  - ZeroFork is the proof point: vending reusable forks and knives "would simply not be possible with traditional vendors"

- **One software platform runs the whole fleet, which turns a hardware sale into recurring revenue**
  - Buyers pay through a store page on their own phone, so there is no card reader or cash hardware to buy
  - Vending machine operators get an admin panel, restock workflow  and can manage machines remotely without site visits

- **Next steps: prove repeatable unit economics, then scale through founder-led sales**
  - Sign 3–5 more niche vendors in different categories to show demand isn't limited to one customer
  - Set software pricing (cut of each transaction) so revenue keeps growing after the hardware is sold
  - Keep the founder booking link on the landing page as the main sales channel until the deal pattern repeats

## Costs

- **Opex: Square takes 2.2% of every sale, with no fixed fee per transaction. Dispensed pays it out of its 7.2% fee**
  - Buyers pay through a Square payment link on their phone, which Square treats as card-not-present (online) at 2.2% in Australia
  - The lower 1.6–1.9% rates only apply to in-person card readers, which the machine doesn't have
  - Server costs are left out of these numbers

- **Customer opex: refilling every 10 dispenses puts a floor of about $5 on the product price**
  - Each refill visit (travel, fuel, about 30 minutes of time) is assumed to cost the seller $20, which is $2 for each item sold
  - The seller keeps each item's margin minus Dispensed's 7.2% fee (5% for Dispensed, 2.2% passed on to Square), and that has to cover the $2 refill cost
  - Minimum price = (visit cost ÷ 10) ÷ (margin − 7.2%):
    - At a 50% margin: $2.34 for a $10 visit, $4.67 for a $20 visit, $7.01 for a $30 visit
    - At a 30% margin: $4.39, $8.77 or $13.16
    - At a 70% margin: $1.59, $3.18 or $4.78
  - Below these prices the seller loses money on refills alone, so cheap snacks don't fit. Specialty items priced at $5 or more, like ZeroFork's cutlery, do

- **Capex: giving a machine away for a 7.2% fee (5% kept after Square) pays back in 1 to 18 months, depending on price and volume**
  - A machine costs Dispensed about $195 to build and ship (metal, powder coat, controller board, motor, power, delivery), so this assumes $195
  - Dispensed keeps 5% × price × sales each week, after paying Square 2.2% out of the 7.2% fee:
    - $5 item: 18 months at 10 sales a week, 9 months at 20 a week, 3.6 months at 50 a week
    - $10 item: 9 months at 10 a week, 4.5 months at 20 a week, 1.8 months at 50 a week
    - $20 item: 4.5 months at 10 a week, 2.3 months at 20 a week, 0.9 months at 50 a week
  - Target sellers of $10+ items who sell 20+ a week, so payback is under 6 months. Low-price, low-volume sellers fail both this test and the refill floor above

## Open point

- **Software pricing:** the site charges 7.2% (excl. GST) per sale and no subscription.
- **Refill visit cost is a guess:** the $20 per visit is an assumption.


# road to 10 customers

- sheet metal fabricator lead time: (look at fastmail eamils to determine)
- exlectronics (4 boards left in stock)
- currently using "old" vending machine CAD models - question how well they work for dispensing 250g packet of beans (does it fit through product hole)
- outreach in person 
    - what to wear
    - what information to have ready
    - how to close deal
    - potential hurdles
- understanding council approval for vending mahcine outside business
- understand how to attache this small vending machine somewhere 
    - wall
    - window
    - floor

# What earlier cycles settled (4 pm-solve cycles, Dec 2026)

## My answers (the CEO's), treat as fixed

- **No electrician.** The machine runs from USB-C, so there is no mains wiring and no electrician sign-off. Plans built around electrician audits or RCD checks are out.
- **No warm intros.** I have no existing relationships with Perth café owners, roasters, landlords or strata managers. Outreach starts cold.
- **Refill cost:** the $20 per visit assumption is fine, and it is the seller's cost, not Dispensed's.
- **The product to fit:** a 250g bag of coffee beans, about 8 × 8 × 19 cm (e.g. Byron Bay Coffee Company 250g).
- **Pick sites by ease, not traffic:** first choose cafés with the clearest USB-C power, weather protection and landlord permission. Optimise for foot traffic only once one machine is proven.

## Plain English, please

I did not understand some earlier questions ("unresolved landlord or LGA consent", "time-boxed Conditional sites"). Use these meanings, and avoid jargon:

- **Landlord consent:** written OK from whoever owns the building to fix the machine to the wall, window or floor and run its power.
- **Council (LGA):** the local council, e.g. City of Perth or City of Vincent. The question is whether a small machine on a café's own frontage needs their approval.
- **Pre-lodgement advice:** asking the council for an opinion before applying for anything. It is often free.

## What earlier cycles proposed (plans, not yet done or verified)

- Start in Northbridge, Leederville and Subiaco (later also Mount Lawley/Maylands and Fremantle).
- Build a list of 30–50 specialty cafés/roasters. Score each on: sells 250g retail bags, a private frontage the café controls, a weather-protected spot with USB-C power from inside, a landlord who can say yes, and no obvious council blocker.
- Check the best 12–15 by phone or walk-in, visit the 5 easiest, and only then book 15-minute founder calls.
- Send one written question to City of Perth and City of Vincent: does a small USB-C vending box on a café's own frontage need approval, and what does it cost?
- Products should be $10+ and sell 20+ a week, so a machine pays back in under 6 months.

## Still open (no answer yet)

- Does the current machine's vend opening and IR beam pass an 8 × 8 × 19 cm bag, or does the CAD need resizing?
- The machine's peak USB-C power draw, plug type, and what weatherproofing (IP rating) it needs outdoors.
- From "road to 10 customers", never answered: fabricator lead time, the 4 boards left in stock, and for in-person outreach what to wear, what to bring, how to close and the likely objections.

# Ask for this cycle

Cycles 2–4 repeated the same plan (list, score, audit 5, write to council) without new facts. Stop re-planning. This cycle, produce things I can use tomorrow:

1. **Named targets:** 15 real Perth cafés/roasters in Northbridge, Leederville and Subiaco that sell 250g retail coffee. For each give the name, address, website or Instagram, and why it fits. Say when a fact is a guess.
2. **Council answer:** what City of Perth and City of Vincent say (or most likely require) for a small USB-C vending box on a café's own frontage, with links to the rules, and the exact email to send each council.
3. **Fit check:** whether an 8 × 8 × 19 cm bag fits the current machine design, and what to change if not.
4. **Walk-in kit:** a one-page script for a cold in-person visit (what to wear, what to bring, the 30-second pitch, the 3 most likely objections with answers, and the close), plus the plain-English landlord consent request to leave behind.
