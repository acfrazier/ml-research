manifest {
    apiVersion = 2,
    name = "Noted Timber Exporter",
    version = "1.0",
    author = "MerchantGuild",
    description = "Withdraw an exact noted stack of Logs via a booth stand and withdrawX.",
    category = "Banking",
    tags = { "banking", "noted", "withdrawX", "stand" },
    settings = {
        exportCount = { type = "number", default = 100, min = 1, max = 10000, label = "Logs to export" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        api.walk.nearestBank()
        api.wait()
        api.bank.openStand(3221, 3215, 0, "booth", {
            name = "Bank booth",
            stand_op = 1,
        })
        api.wait()
        local want = api.settings.num("exportCount", 100)
        local stock = api.bank.count(1511) or 0
        if stock < want then
            api.bank.close()
            api.stop(string.format("Only %d Logs in bank (need %d)", stock, want))
        end
        local gen = api.bank.generation()
        api.bank.setNoteMode(true)
        api.wait()
        api.bank.withdrawX({
            name = "Logs",
            count = want,
            bank_item_id = 1511,
            lands_as_id = 1512,
            action = "Withdraw-X",
            bank_generation = gen,
        })
        api.wait()
        api.bank.setNoteMode(false)
        local closed = api.bank.close()
        api.log("Exported", want, "noted Logs; close status:", closed.status)
        api.stop("Noted export finished")
    end,
    onStop = function(reason: string)
        api.log("Noted Timber Exporter stopped:", reason)
    end,
}
