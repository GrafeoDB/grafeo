# A file that 0.6.3 salvaged

`salvaged.grafeo`, its log `salvaged.grafeo.wal/` and the backup directory `backups/`, written by
the 0.6.3 engine with every commit synced: Alix, Gus and Mia committed, a full backup, Hans
committed, a crash, one byte of Gus's commit damaged, a salvaging open (which kept Alix and set the
rest aside in `damaged-*`), Vincent committed, and a close. 0.6.3 would then accept an incremental
backup into `backups/`, whose chain holds Gus and Mia. `damaged-bytes.txt` holds the 32 bytes around
the damage, in hex. `backup_chain_without_cursor.rs` opens a copy.
