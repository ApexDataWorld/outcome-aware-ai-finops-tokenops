from __future__ import annotations


class TokenOpsCache:
    def __init__(self, operating_cost: float = 0.00001):
        self.store: dict[str, dict] = {}
        self.operating_cost = operating_cost

    @staticmethod
    def key(signature: str, entity_key: str, policy_version: str) -> str:
        return f"{signature}|{entity_key}|{policy_version}"

    def get(self, signature: str, entity_key: str, policy_version: str) -> tuple[bool, bool, dict | None]:
        exact = self.key(signature, entity_key, policy_version)
        if exact in self.store:
            return True, True, self.store[exact]
        prefix = f"{signature}|"
        for key, value in self.store.items():
            if key.startswith(prefix):
                parts = key.split("|")
                return True, parts[1] == entity_key and parts[2] == policy_version, value
        return False, False, None

    def set(self, signature: str, entity_key: str, policy_version: str, value: dict) -> None:
        self.store[self.key(signature, entity_key, policy_version)] = value

    def savings(self, avoided_cost: float, hit: bool, validated: bool) -> float:
        if not (hit and validated):
            return 0.0
        return max(avoided_cost - self.operating_cost, 0.0)
