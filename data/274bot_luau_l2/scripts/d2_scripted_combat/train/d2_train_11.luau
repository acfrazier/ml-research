manifest {
    apiVersion = 2,
    name = "Multi-ID Demon Slayer",
    version = "1.0.0",
    author = "carol",
    description = "Slays Lesser and Greater Demons by NPC ID list with automatic Shark bank restock.",
    category = "Combat",
    tags = { "slayer", "demons", "banking" },
    settings = {
        min_sharks = { type = "number", default = 4, min = 1, max = 16, label = "Min Sharks" },
    },
    capabilities = {},
}

local DEMON_IDS = { 82, 83, 84 }
local DEMON_BOX = { min_x = 2830, min_z = 9545, max_x = 2865, max_z = 9580, level = 0 }

local function restockSharks(api: Api)
    if api.bank.openNearest().status ~= "done" then return end
    if (api.bank.count("Shark") or 0) == 0 then
        api.bank.close()
        api.stop("Bank out of Sharks")
    end
    api.bank.withdraw("Shark", "Withdraw-10")
    api.bank.close()
end

return {
    tick = function(api: Api)
        local minSharks = math.floor(api.settings.num("min_sharks", 4))
        if api.inventory.count("Shark") < minSharks then
            restockSharks(api)
        end
        local res = api.combat.fight({
            target = { npcId = DEMON_IDS },
            pick = "random",
            notTargetingOthers = true,
            area = DEMON_BOX,
            style = "melee",
            meleeMode = "aggressive",
            prayer = true,
            food = true,
            potions = true,
            budgetTicks = 200,
        })
        if res.kind == "done" and res.value and res.value.report then
            api.log("Demon:", res.value.report["end"], "prayerDoses:", res.value.report.prayerDoses)
        end
        api.wait()
    end,
}
