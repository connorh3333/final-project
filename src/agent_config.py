class AgentConfig:
    def __init__(self, system_prompt: str, temperature: float, role: str | None = None) -> None:
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.role = role