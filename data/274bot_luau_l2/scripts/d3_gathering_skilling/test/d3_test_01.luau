manifest {
    apiVersion = 2,
    name = "Falador Clay Silver Miner",
    version = "1.0",
    author = "QuarryGuild",
    description = "Mine clay and silver at a custom tile and bank at Falador West.",
    category = "Gathering",
    tags = { "mining", "clay", "silver", "falador" },
    settings = {
        radius = { type = "number", default = 10, min = 4, max = 24, label = "Mine radius" },
        buyPick = { type = "boolean", default = true, label = "Buy pickaxe if needed" },
    },
    capabilities = {},
}

local banked = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local res = api.gather.run({
            skill = "Mining",
            miningResources = { "clay", "silver" },
            targetPreference = "Nearest",
            tickMethod = "Off",
            location = "Custom",
            customTile = { x = 2978, z = 3238, level = 0 },
            radius = api.settings.num("radius", 10),
            disposition = "Bank",
            bank = "Falador West",
            buyTools = api.settings.bool("buyPick", true),
        })
        if res.kind == "done" and res.value ~= nil and res.value.counts ~= nil then
            banked = res.value.counts.deposited
        end
        api.stop("Falador mining done; banked=" .. tostring(banked))
    end,
    onStop = function(reason: string)
        api.log("Falador Clay Silver Miner stopped:", reason)
    end,
}
