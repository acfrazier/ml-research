manifest {
    apiVersion = 2,
    name = "Fire Giants LongRange Swap",
    version = "1.0.0",
    author = "alice",
    description = "Swaps out melee helm before running longRange ranged combat against Fire giants.",
    category = "Combat",
    tags = { "ranged", "slayer", "equipment" },
    settings = {
        unequip_helm = { type = "boolean", default = true, label = "Remove Melee Helm" },
    },
    capabilities = {},
}

local swapped = false

local function prepareRangedGear(api: Api)
    if swapped then return end
    if api.settings.bool("unequip_helm", true) then
        for _, worn in ipairs(api.equipment.items()) do
            if worn.name == "Rune full helm" then
                api.equipment.remove("Rune full helm")
                break
            end
        end
    end
    if api.inventory.count("Rune scimitar") > 0 then
        api.equipment.wear("Rune scimitar")
    end
    swapped = true
end

return {
    tick = function(api: Api)
        prepareRangedGear(api)
        local res = api.combat.fight({
            target = { npc = "Fire giant" },
            pick = "lowestHealth",
            radius = 10,
            lostRadius = 16,
            style = "ranged",
            rangedMode = "longRange",
            food = true,
            potions = true,
        })
        if res.kind == "done" and res.value and res.value.report then
            api.log("Fire giant:", res.value.report["end"], "food used:", res.value.report.food)
        end
        api.wait()
    end,
}
