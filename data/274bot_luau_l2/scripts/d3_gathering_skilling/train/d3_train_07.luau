manifest {
    apiVersion = 2,
    name = "Varrock Bronze Miner",
    version = "1.0",
    author = "SmeltRun",
    description = "Mine copper and tin around a custom tile and bank at Varrock East.",
    category = "Gathering",
    tags = { "mining", "copper", "tin", "custom-tile" },
    settings = {
        mineX = { type = "number", default = 3285, min = 1000, max = 5000, label = "Custom tile X" },
        mineZ = { type = "number", default = 3365, min = 1000, max = 5000, label = "Custom tile Z" },
        radius = { type = "number", default = 14, min = 4, max = 32, label = "Mine radius" },
    },
    capabilities = {},
}

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local before = api.stat("mining")
        local startXp = if before ~= nil then before.xp else 0
        local outcome = api.gather.run({
            skill = "Mining",
            miningResources = { "copper", "tin" },
            targetPreference = "Best tier",
            tickMethod = "Off",
            location = "Custom",
            customTile = {
                x = api.settings.num("mineX", 3285),
                z = api.settings.num("mineZ", 3365),
                level = 0,
            },
            radius = api.settings.num("radius", 14),
            disposition = "Bank",
            bank = "Varrock East",
            coinTarget = 500,
            buyTools = true,
            deathPolicy = "Stop",
            maxDeaths = 0,
        })
        local after = api.stat("mining")
        local gained = if after ~= nil then after.xp - startXp else 0
        if outcome.kind == "done" and outcome.value ~= nil and outcome.value.counts ~= nil then
            local c = outcome.value.counts
            api.log("Deposited:", c.deposited, "Trips:", c.trips, "Reported XP:", c.xp, "Stat delta:", gained)
        end
        api.stop("Bronze mining finished")
    end,
}
