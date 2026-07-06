"""Maintenance CLI for the `tool_escalations` table — reviewing the "needs
a real tool" backlog and retiring rows once one exists. Not wired into the
app; run via `just list-escalations` / `just promote-escalation <id>` /
`just delete-escalation <id>`.

`mark_promoted` alone isn't enough to stop a question from being served the
old escalation answer forever — see `EscalationStore.find_similar`'s own
docstring — but it *does* stop that immediately (find_similar excludes
promoted rows), so `delete` is optional cleanup, not required for
correctness. Kept separate from `promote` so a developer can choose to keep
promoted rows as history.
"""

import argparse
import asyncio

from storages.providers import get_escalation_store


async def _list(tool_group: str | None, limit: int) -> None:
    async with get_escalation_store() as store:
        rows = await store.list_pending(tool_group=tool_group, limit=limit)
    if not rows:
        print("No pending escalations.")
        return
    for row in rows:
        print(f"[{row.id}] ({row.tool_group}, {row.created_at}) {row.question!r}")
        print(f"    -> [{row.reply_schema}] {row.reply_payload!r}")


async def _promote(escalation_id: str) -> None:
    async with get_escalation_store() as store:
        row = await store.mark_promoted(escalation_id)
    if row is None:
        print(f"No escalation found with id {escalation_id!r}.")
        raise SystemExit(1)
    print(f"Promoted [{row.id}] — excluded from the reuse cache from now on.")


async def _delete(escalation_id: str) -> None:
    async with get_escalation_store() as store:
        deleted = await store.delete(escalation_id)
    if not deleted:
        print(f"No escalation found with id {escalation_id!r}.")
        raise SystemExit(1)
    print(f"Deleted [{escalation_id}].")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List escalations with no tool yet")
    list_parser.add_argument("--tool-group", default=None)
    list_parser.add_argument("--limit", type=int, default=50)

    promote_parser = subparsers.add_parser(
        "promote", help="Mark an escalation as covered by a real tool now"
    )
    promote_parser.add_argument("escalation_id")

    delete_parser = subparsers.add_parser("delete", help="Permanently delete an escalation row")
    delete_parser.add_argument("escalation_id")

    args = parser.parse_args()

    if args.command == "list":
        asyncio.run(_list(args.tool_group, args.limit))
    elif args.command == "promote":
        asyncio.run(_promote(args.escalation_id))
    elif args.command == "delete":
        asyncio.run(_delete(args.escalation_id))


if __name__ == "__main__":
    main()
