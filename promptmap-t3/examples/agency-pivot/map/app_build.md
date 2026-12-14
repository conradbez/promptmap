Implement the onboarding specification in the workspace file `app/onboarding.py`.

Keep its public interface: `SEGMENT` (the target segment word from the specification) and
`onboard(user: dict) -> dict` returning `{"completed": bool, "steps": [str, ...],
"sales_call_required": bool, "account": dict}`. Use only the Python standard library.

The acceptance check calls `onboard({"email": "someone@example.com", "segment": SEGMENT})` and
requires `completed` to be true with `sales_call_required` false and no sales or demo step: a
sign-up alone must complete onboarding. Optional later steps may be listed but must not gate it.
List `app/onboarding.py` in `artifacts`. In `manifest`, describe the files you changed and
how you verified them.
