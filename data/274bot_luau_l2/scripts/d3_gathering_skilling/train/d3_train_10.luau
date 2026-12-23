manifest {
    apiVersion = 2,
    name = "Edgeville Deep Miner",
    version = "1.0",
    author = "DeepVein",
    description = "Mine coal and mithril with wilderness permissions and reserve teleports.",
    category = "Gathering",
    tags = { "mining", "wilderness", "teleport", "mithril" },
    settings = {
        allowWildy = { type = "boolean", default = true, label = "Allow Wilderness", group = "Risk" },
        reserveCasts = { type = "number", default = 3, min = 1, max = 20, label = "Varrock teleport casts", group = "Risk" },
        foodCount = { type = "number", default = 8, min = 0, max = 20, label = "Sharks per trip", group = "Safety" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local outcome = api.gather.run({
            skill = "Mining",
            miningResources = { "coal", "mithril" },
            targetPreference = "Best tier",
            location = "Auto",
            disposition = "Bank",
            bank = "Edgeville",
            food = "Shark",
            foodTarget = api.settings.num("foodCount", 8),
            eatBelow = 50,
            reserveTeleport = "Varrock Teleport",
            reserveCasts = api.settings.num("reserveCasts", 3),
            allowTeleports = true,
            allowWilderness = api.settings.bool("allowWildy", true),
            allowDangerZones = true,
            deathPolicy = "Stop",
            maxDeaths = 1,
        })
        if outcome.kind == "done" and outcome.value ~= nil then
            local v = outcome.value
            api.log("Deep miner ended:", v["end"], "reason:", v.reason)
            if v.counts ~= nil then
                api.log("Trips:", v.counts.trips, "Deposited:", v.counts.deposited, "XP:", v.counts.xp)
            end
        end
        api.stop("Deep mining finished")
    end,
}
