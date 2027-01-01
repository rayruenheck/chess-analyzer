import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Stripped because a host's variables form keeps the line break that comes along
    # with a pasted token, and a header with one in it cannot be sent.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", str_strip_whitespace=True
    )

    stockfish_path: str = "stockfish"
    stockfish_default_depth: int = 18
    # Engines running side by side. Positions are independent, so throughput scales
    # with processes far better than with threads inside one process -- and each
    # engine is pinned to a single thread anyway, because a fixed-depth search is
    # only reproducible that way and the (fen, depth) cache assumes it is.
    # Default to physical cores: os.cpu_count() reports SMT siblings, and two
    # engines contending for one core mostly queue rather than compute.
    stockfish_workers: int = max(1, (os.cpu_count() or 2) // 2)
    # Transposition table per engine, so the pool's total is this times the worker
    # count. Kept modest because sixteen processes at 256MB would swap.
    stockfish_hash_mb: int = 128
    # Analyses running at once; the rest wait in line. They share the engines above,
    # so raising this makes each one slower, not the whole lot faster.
    analysis_concurrency: int = 2
    # Analyses allowed to wait. Beyond this, new ones are turned away.
    analysis_queue_limit: int = 20

    db_path: str = "data/chess_analyzer.db"
    # Hosted database. When the URL is set it is used instead of db_path.
    turso_database_url: str = ""
    turso_auth_token: str = ""

    lichess_token: str = ""
    lichess_base_url: str = "https://lichess.org"
    lichess_explorer_base_url: str = "https://explorer.lichess.org"
    # Syzygy, complete to 7 pieces. A different host from the explorer, and
    # unlike it needs no token.
    lichess_tablebase_base_url: str = "https://tablebase.lichess.ovh"
    lichess_user_agent: str = "chess-analyzer-app (contact: rayruenheck@gmail.com)"

    chesscom_base_url: str = "https://api.chess.com/pub"
    chesscom_user_agent: str = "chess-analyzer-app"

    # Lichess login needs no registration; this only names the app to its users.
    lichess_client_id: str = "chess-analyzer-app"
    # The address users visit, e.g. https://chess.example.com. Login redirects are
    # built from it. Empty means "whatever host the request came in on", which is
    # right locally; set it when hosted, where a proxy can hide the real address.
    public_url: str = ""
    # Both set by Railway itself, never by hand.
    railway_project_id: str = ""
    railway_public_domain: str = ""

    # Claude writes the coaching prose. It never evaluates positions -- Stockfish is
    # the source of truth, and the model only explains numbers it is handed.
    # Users bring their own keys; this one is only for the accounts listed next to it,
    # as "lichess:name,chesscom:name". With none listed it is not used at all.
    anthropic_api_key: str = ""
    server_key_accounts: str = ""
    # Encrypts users' saved keys. Losing or changing it means they re-enter them.
    key_encryption_secret: str = ""
    llm_model: str = "claude-opus-5"
    # Per-move blurbs run at low effort; the multi-game report overrides to high.
    llm_effort: str = "low"
    # Generous on purpose. Thinking tokens are drawn from this same budget, so a
    # report at high effort can spend most of it reasoning before it starts writing;
    # too low a ceiling truncates the JSON mid-string and the whole call is wasted.
    llm_max_tokens: int = 32000

    @property
    def site_url(self) -> str:
        """The address users visit, when it is known."""
        if self.public_url:
            return self.public_url.rstrip("/")
        return f"https://{self.railway_public_domain}" if self.railway_public_domain else ""

    @property
    def hosted(self) -> bool:
        """Open to strangers, rather than running on someone's own computer."""
        return bool(self.site_url or self.railway_project_id)


settings = Settings()
