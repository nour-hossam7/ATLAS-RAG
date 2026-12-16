"""Associate persisted messages with the query run that produced them."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "9a6cf37db2c1"
down_revision: Union[str, None] = "66abcfd0b3aa"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("query_run_id", sa.Uuid(), nullable=True))
    op.create_foreign_key(
        "fk_messages_query_run_id_query_runs",
        "messages",
        "query_runs",
        ["query_run_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index("ix_messages_query_run_id", "messages", ["query_run_id"])


def downgrade() -> None:
    op.drop_index("ix_messages_query_run_id", table_name="messages")
    op.drop_constraint("fk_messages_query_run_id_query_runs", "messages", type_="foreignkey")
    op.drop_column("messages", "query_run_id")
