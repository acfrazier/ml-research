manifest {
    apiVersion = 2,
    name = "Auto Bait Fisher",
    version = "1.0",
    author = "TideLine",
    description = "Auto-locate fishing spots, restock bait and tools, and bank catches.",
    category = "Gathering",
    tags = { "fishing", "banking", "auto" },
    settings = {
        baitTarget = { type = "number", default = 250, min = 20, max = 2000, label = "Bait target" },
        coinTarget = { type = "number", default = 1000, min = 0, max = 50000, label = "Coin reserve" },
        bankCatches = { type = "boolean", default = true, label = "Bank fish" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local fishStat = api.stat("fishing")
        local lvl = if fishStat ~= nil then fishStat.level else 1
        api.log("Launching fishing session at level", lvl)
        local outcome = api.gather.run({
            skill = "Fishing",
            fishingMethod = "fishing.saltfish.op1",
            location = "Auto",
            disposition = if api.settings.bool("bankCatches", true) then "Bank" else "Power",
            bank = "Nearest",
            baitTarget = api.settings.num("baitTarget", 250),
            coinTarget = api.settings.num("coinTarget", 1000),
            buyTools = true,
        })
        if outcome.kind == "done" and outcome.value ~= nil then
            api.log("Fishing ended:", outcome.value["end"])
        else
            api.log("Fishing interrupted:", outcome.kind, outcome.reason)
        end
        api.stop("Fishing run complete")
    end,
}
